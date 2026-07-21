"""
Shared configuration for the BTC prediction pipeline.

Every value can be overridden via an environment variable so the exact
same codebase runs unmodified on the always-on N100 box (collector +
inference) and on the beefier training workstation. Defaults are sane
for local/dev use.
"""
import os
from pathlib import Path


def _env(name, default, cast=str):
    val = os.environ.get(name)
    if val is None:
        return default
    return cast(val)


def _env_bool(name, default):
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "")


# --- Market / exchange -----------------------------------------------------
SYMBOL = _env("BTC_SYMBOL", "BTCUSDT")
BINANCE_BASE_URL = _env("BINANCE_BASE_URL", "https://api.binance.com")
# Candle granularity that gets collected/stored. Binance kline intervals,
# e.g. "1m", "5m", "15m", "1h".
KLINE_INTERVAL = _env("BTC_KLINE_INTERVAL", "1m")

# --- Storage -----------------------------------------------------------------
BASE_DIR = Path(_env("BTC_BASE_DIR", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(_env("BTC_DB_PATH", str(DATA_DIR / "market.db")))
MODEL_DIR = Path(_env("BTC_MODEL_DIR", str(BASE_DIR / "models")))
REPORT_DIR = Path(_env("BTC_REPORT_DIR", str(BASE_DIR / "reports")))

for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Labeling / prediction target --------------------------------------------
# Predict direction this many candles ahead. With KLINE_INTERVAL="1m" and
# HORIZON_CANDLES=15 the model predicts "where will price be in 15 minutes".
HORIZON_CANDLES = _env("BTC_HORIZON_CANDLES", 15, int)
# A future move smaller than this fraction (0.0015 = 0.15%) is labeled "flat"
# rather than up/down. Tune based on the instrument's typical volatility at
# your chosen interval/horizon.
MOVEMENT_THRESHOLD_PCT = _env("BTC_MOVEMENT_THRESHOLD_PCT", 0.0015, float)

CLASS_NAMES = ["down", "flat", "up"]

# --- Feature engineering ------------------------------------------------------
# Rolling windows (in candles) used for moving averages / volatility / RSI etc.
MA_WINDOWS = (5, 10, 20, 50, 100)
RSI_WINDOW = 14
BB_WINDOW = 20
ATR_WINDOW = 14
RETURN_LAGS = (1, 3, 5, 10, 20, 60)

# --- Collector (N100) ----------------------------------------------------------
COLLECTOR_HOST = _env("BTC_COLLECTOR_HOST", "0.0.0.0")
COLLECTOR_PORT = _env("BTC_COLLECTOR_PORT", 8000, int)
# How often the collector checks whether a new candle has closed.
POLL_SECONDS = _env("BTC_POLL_SECONDS", 10, int)
# On startup, backfill everything missing between the last stored candle
# and now (or the last BACKFILL_DAYS if the DB is empty).
BACKFILL_ON_START = _env_bool("BTC_BACKFILL_ON_START", True)
BACKFILL_DAYS_IF_EMPTY = _env("BTC_BACKFILL_DAYS_IF_EMPTY", 30, int)

# --- Inference (N100) ----------------------------------------------------------
INFERENCE_HOST = _env("BTC_INFERENCE_HOST", "0.0.0.0")
INFERENCE_PORT = _env("BTC_INFERENCE_PORT", 8001, int)
# How often the daemon checks for a freshly closed candle to score.
INFERENCE_POLL_SECONDS = _env("BTC_INFERENCE_POLL_SECONDS", 10, int)

# --- HTTP client behaviour -----------------------------------------------------
HTTP_TIMEOUT_SECONDS = _env("BTC_HTTP_TIMEOUT_SECONDS", 15, float)
HTTP_MAX_RETRIES = _env("BTC_HTTP_MAX_RETRIES", 5, int)
