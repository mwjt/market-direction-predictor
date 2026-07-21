"""
Feature engineering shared by train.py and predict.py.

Using the exact same function for both is what keeps training/serving
skew from creeping in — never reimplement this logic twice.

Input: a DataFrame of OHLCV candles, ascending by time, with at least
the columns produced by common.db.fetch_klines (open_time, open, high,
low, close, volume, quote_volume, trades, taker_buy_base, taker_buy_quote).

Output: the same DataFrame with feature columns appended. No lookahead —
every feature at row i is computable from data available at candle i's
close, which is exactly when predict.py will call this in production.
"""
import numpy as np
import pandas as pd

from common import config


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder's smoothing (equivalent to an EMA with alpha=1/window)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)  # neutral when undefined (e.g. no losses yet)


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def _atr(df: pd.DataFrame, window: int) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds feature columns in place-ish (returns a new DataFrame). Rows at
    the start of the frame that don't have enough history for the longest
    rolling window will contain NaNs — callers should drop those before
    training, and predict.py should always pull enough history (see
    MIN_CANDLES_REQUIRED below) so the *latest* row is fully populated."""
    df = df.sort_values("open_time").reset_index(drop=True).copy()
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]

    # --- returns at several lags ---
    for lag in config.RETURN_LAGS:
        df[f"ret_{lag}"] = close.pct_change(lag)
        df[f"logret_{lag}"] = np.log(close / close.shift(lag))

    # --- moving averages (as ratio to current price, so it's scale-free) ---
    for w in config.MA_WINDOWS:
        sma = close.rolling(w).mean()
        ema = close.ewm(span=w, adjust=False).mean()
        df[f"sma_{w}_ratio"] = close / sma - 1
        df[f"ema_{w}_ratio"] = close / ema - 1

    # --- volatility ---
    for w in (10, 20, 50):
        df[f"volatility_{w}"] = close.pct_change().rolling(w).std()

    # --- RSI ---
    df["rsi"] = _rsi(close, config.RSI_WINDOW)

    # --- MACD ---
    macd_line, signal_line, hist = _macd(close)
    df["macd"] = macd_line / close  # normalized by price to stay scale-free
    df["macd_signal"] = signal_line / close
    df["macd_hist"] = hist / close

    # --- Bollinger Bands ---
    bb_mid = close.rolling(config.BB_WINDOW).mean()
    bb_std = close.rolling(config.BB_WINDOW).std()
    df["bb_pct_b"] = (close - (bb_mid - 2 * bb_std)) / ((4 * bb_std).replace(0, np.nan))
    df["bb_width"] = (4 * bb_std) / bb_mid

    # --- ATR (normalized) ---
    df["atr_pct"] = _atr(df, config.ATR_WINDOW) / close

    # --- candle shape ---
    df["candle_body_pct"] = (close - df["open"]) / df["open"]
    df["candle_range_pct"] = (high - low) / df["open"]
    upper_wick = high - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - low
    df["upper_wick_pct"] = upper_wick / df["open"]
    df["lower_wick_pct"] = lower_wick / df["open"]

    # --- volume ---
    vol_mean_20 = volume.rolling(20).mean()
    vol_std_20 = volume.rolling(20).std()
    df["volume_zscore_20"] = (volume - vol_mean_20) / vol_std_20.replace(0, np.nan)
    df["taker_buy_ratio"] = df["taker_buy_base"] / volume.replace(0, np.nan)
    df["quote_volume_ratio"] = df["quote_volume"] / (df["quote_volume"].rolling(20).mean())

    # --- time of day / week (cyclical encoding, UTC) ---
    ts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    minute_of_day = ts.dt.hour * 60 + ts.dt.minute
    day_of_week = ts.dt.dayofweek
    df["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    df["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    df["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    df["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def feature_columns() -> list:
    """The canonical, ordered list of feature column names. Both train.py
    and predict.py must use this list (not "everything not a raw OHLCV
    column") so the model always sees the same columns in the same order."""
    cols = []
    for lag in config.RETURN_LAGS:
        cols += [f"ret_{lag}", f"logret_{lag}"]
    for w in config.MA_WINDOWS:
        cols += [f"sma_{w}_ratio", f"ema_{w}_ratio"]
    for w in (10, 20, 50):
        cols.append(f"volatility_{w}")
    cols += ["rsi", "macd", "macd_signal", "macd_hist", "bb_pct_b", "bb_width", "atr_pct"]
    cols += ["candle_body_pct", "candle_range_pct", "upper_wick_pct", "lower_wick_pct"]
    cols += ["volume_zscore_20", "taker_buy_ratio", "quote_volume_ratio"]
    cols += ["tod_sin", "tod_cos", "dow_sin", "dow_cos"]
    return cols


def min_candles_required() -> int:
    """How many trailing candles predict.py must fetch so the most recent
    row's features are fully non-NaN (longest rolling window + a margin)."""
    return max(config.MA_WINDOWS) + 50


def label_direction(df: pd.DataFrame, horizon: int, threshold: float) -> pd.Series:
    """Future return over `horizon` candles ahead, bucketed into
    down/flat/up using `threshold` (fractional, e.g. 0.0015). Uses
    close.shift(-horizon), i.e. genuinely future data — only ever call
    this for training/labeling, never as a live feature."""
    future_close = df["close"].shift(-horizon)
    fwd_return = future_close / df["close"] - 1
    labels = pd.Series("flat", index=df.index)
    labels[fwd_return > threshold] = "up"
    labels[fwd_return < -threshold] = "down"
    labels[fwd_return.isna()] = np.nan
    return labels
