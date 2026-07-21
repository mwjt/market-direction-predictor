"""
Trains the BTC direction-classification model.

Meant to run on a proper workstation (not the N100) since it does the
history download + feature computation + gradient boosting fit. LightGBM
is CPU-only here on purpose — it trains fast on tabular data like this
even without a GPU, and it avoids any ROCm/ML-on-AMD-GPU headaches.

Data sources (--source):
  api    : downloads historical candles directly from Binance, caching
           them into data/history.db so re-running doesn't re-download.
  local  : uses only whatever the collector has already stored in
           data/market.db (useful once you've been running the collector
           a while and want to fit on "real" collected data).
  both   : merges api-cached history with the local collector DB
           (default — most data, no downside).

Usage:
    python -m training.train
    python -m training.train --history-days 365 --horizon 30 --source api
    python -m training.train --source local   # once you have enough live data

Retraining: this script is idempotent and safe to re-run periodically
(e.g. weekly via cron) as more data accumulates — each run downloads/
loads whatever is available and produces a new versioned model artifact;
predict.py always picks up the newest one automatically.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

from common import binance_client, config, db, features


def _now_ms() -> int:
    return int(time.time() * 1000)


def fetch_and_cache_history(symbol: str, interval: str, history_days: int,
                             cache_db_path: Path) -> pd.DataFrame:
    """Downloads history from Binance into a local cache DB, only fetching
    what's missing since the last run, then returns the full cached range
    as a DataFrame."""
    conn = db.connect(cache_db_path)
    try:
        target_start = _now_ms() - history_days * 86_400_000
        latest_cached = db.latest_open_time(conn, symbol, interval)
        step_ms = binance_client.interval_to_ms(interval)
        fetch_start = max(latest_cached + step_ms, target_start) if latest_cached else target_start

        if fetch_start < _now_ms():
            print(f"[train] Fetching {symbol} {interval} history from "
                  f"{datetime.fromtimestamp(fetch_start/1000, tz=timezone.utc)} to now...")
            rows = binance_client.fetch_klines_range(symbol, interval, start_time_ms=fetch_start)
            inserted = db.insert_klines(conn, rows)
            print(f"[train] Fetched {len(rows)} candles, inserted {inserted} new")
        else:
            print("[train] Cache already up to date")

        all_rows = db.fetch_klines(conn, symbol, interval, since_open_time=target_start)
        return pd.DataFrame(all_rows)
    finally:
        conn.close()


def load_local(symbol: str, interval: str, db_path: Path) -> pd.DataFrame:
    if not Path(db_path).exists():
        print(f"[train] No local DB found at {db_path}, skipping")
        return pd.DataFrame()
    conn = db.connect(db_path)
    try:
        rows = db.fetch_klines(conn, symbol, interval)
        return pd.DataFrame(rows)
    finally:
        conn.close()


def chronological_split(df: pd.DataFrame, val_frac: float, test_frac: float, embargo: int):
    """Splits a time-ordered DataFrame into train/val/test with an embargo
    gap around each boundary. The embargo matters here because the label
    at row i depends on close price `horizon` candles ahead — without a
    gap, rows just before a split boundary would leak information about
    rows just after it (and vice versa)."""
    n = len(df)
    test_n = int(n * test_frac)
    val_n = int(n * val_frac)
    test_start = n - test_n
    val_start = test_start - val_n

    train_df = df.iloc[: max(val_start - embargo, 0)]
    val_df = df.iloc[val_start: max(test_start - embargo, val_start)]
    test_df = df.iloc[test_start:]
    return train_df, val_df, test_df


def train_model(train_df, val_df, feature_cols, class_names, lgb_params):
    import lightgbm as lgb

    label_to_idx = {c: i for i, c in enumerate(class_names)}
    y_train = train_df["label"].map(label_to_idx).astype(int)
    y_val = val_df["label"].map(label_to_idx).astype(int)
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]

    classes_present = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes_present, y=y_train)
    class_weight_map = dict(zip(classes_present, weights))
    sample_weight = y_train.map(class_weight_map)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(class_names),
        n_estimators=lgb_params["n_estimators"],
        learning_rate=lgb_params["learning_rate"],
        num_leaves=lgb_params["num_leaves"],
        max_depth=lgb_params["max_depth"],
        min_child_samples=lgb_params["min_child_samples"],
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=0)],
    )
    return model


def evaluate(model, test_df, feature_cols, class_names):
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    y_true = test_df["label"].map(label_to_idx).astype(int)
    X_test = test_df[feature_cols]
    y_pred = model.predict(X_test)

    report = classification_report(y_true, y_pred, target_names=class_names,
                                     output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    acc = accuracy_score(y_true, y_pred)

    # Baseline: always predicting the majority class, so accuracy alone
    # can be judged against something.
    majority_acc = y_true.value_counts(normalize=True).max()

    return {
        "accuracy": acc,
        "majority_class_baseline_accuracy": float(majority_acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": class_names,
        "n_test_samples": int(len(test_df)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train the BTC direction model")
    parser.add_argument("--symbol", default=config.SYMBOL)
    parser.add_argument("--interval", default=config.KLINE_INTERVAL)
    parser.add_argument("--source", choices=["api", "local", "both"], default="both")
    parser.add_argument("--history-days", type=int, default=730,
                         help="How much history to use/download when --source includes 'api'")
    parser.add_argument("--horizon", type=int, default=config.HORIZON_CANDLES)
    parser.add_argument("--threshold", type=float, default=config.MOVEMENT_THRESHOLD_PCT)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--min-child-samples", type=int, default=100)
    parser.add_argument("--output-dir", default=str(config.MODEL_DIR))
    parser.add_argument("--report-dir", default=str(config.REPORT_DIR))
    parser.add_argument("--history-cache-db", default=str(config.DATA_DIR / "history.db"))
    parser.add_argument("--local-db", default=str(config.DB_PATH))
    args = parser.parse_args()

    frames = []
    if args.source in ("api", "both"):
        frames.append(fetch_and_cache_history(args.symbol, args.interval, args.history_days,
                                                Path(args.history_cache_db)))
    if args.source in ("local", "both"):
        frames.append(load_local(args.symbol, args.interval, Path(args.local_db)))

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise SystemExit("No data available from any source — run the collector for a while, "
                          "or use --source api to download history.")

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["open_time"])
    df = df.sort_values("open_time").reset_index(drop=True)
    print(f"[train] Combined dataset: {len(df)} candles spanning "
          f"{pd.to_datetime(df['open_time'].iloc[0], unit='ms')} to "
          f"{pd.to_datetime(df['open_time'].iloc[-1], unit='ms')}")

    if len(df) < features.min_candles_required() + args.horizon + 500:
        print("[train] WARNING: this is a small dataset for a first model — accuracy will be "
              "noisy. Consider a longer --history-days, or re-run this script periodically as "
              "the collector accumulates more live data (results only get more reliable).")

    feat_df = features.build_features(df)
    feat_df["label"] = features.label_direction(feat_df, args.horizon, args.threshold)
    feature_cols = features.feature_columns()

    clean_df = feat_df.dropna(subset=feature_cols + ["label"]).reset_index(drop=True)
    print(f"[train] {len(clean_df)} usable rows after dropping warmup/lookahead NaNs")
    print("[train] Label distribution:\n", clean_df["label"].value_counts())

    train_df, val_df, test_df = chronological_split(
        clean_df, args.val_frac, args.test_frac, embargo=args.horizon
    )
    print(f"[train] Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    if min(len(train_df), len(val_df), len(test_df)) < 50:
        raise SystemExit("Not enough data for a meaningful train/val/test split. "
                          "Increase --history-days or let the collector run longer.")

    lgb_params = dict(
        n_estimators=args.n_estimators, learning_rate=args.learning_rate,
        num_leaves=args.num_leaves, max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
    )
    model = train_model(train_df, val_df, feature_cols, config.CLASS_NAMES, lgb_params)
    metrics = evaluate(model, test_df, feature_cols, config.CLASS_NAMES)
    print(f"[train] Test accuracy: {metrics['accuracy']:.4f} "
          f"(majority-class baseline: {metrics['majority_class_baseline_accuracy']:.4f})")
    print(json.dumps(metrics["classification_report"], indent=2))

    trained_at = datetime.now(timezone.utc)
    version = trained_at.strftime("%Y%m%dT%H%M%SZ")
    model_name = f"btc_model_{args.symbol}_{args.interval}_h{args.horizon}_{version}"

    import joblib
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{model_name}.joblib"
    artifact = {
        "model": model,
        "feature_columns": feature_cols,
        "class_names": config.CLASS_NAMES,
        "symbol": args.symbol,
        "interval": args.interval,
        "horizon_candles": args.horizon,
        "movement_threshold_pct": args.threshold,
        "trained_at": trained_at.isoformat(),
        "version": version,
        "n_train_rows": len(train_df),
        "n_val_rows": len(val_df),
        "n_test_rows": len(test_df),
        "metrics": metrics,
    }
    joblib.dump(artifact, model_path)
    (output_dir / "latest.txt").write_text(model_path.name)
    print(f"[train] Saved model to {model_path}")

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"train_report_{version}.json"
    report = {k: v for k, v in artifact.items() if k != "model"}
    feature_importance = sorted(
        zip(feature_cols, model.feature_importances_.tolist()), key=lambda x: -x[1]
    )
    report["feature_importance"] = feature_importance
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"[train] Saved report to {report_path}")


if __name__ == "__main__":
    main()
