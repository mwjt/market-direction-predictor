"""
Inference service — meant to run continuously (systemd service) on the
same low-power box as the collector, reading straight from its SQLite
DB. Cheap: one gradient-boosted-tree prediction per new candle, nothing
GPU-hungry.

What it does:
  1. Watches for newly-closed candles and scores them with the latest
     trained model, storing each prediction.
  2. Resolves past predictions once enough time has passed to know the
     actual outcome, so accuracy can be tracked over time.
  3. Serves predictions + a running performance report over HTTP.

Run modes:
    python -m inference.predict                 # serve (default, runs uvicorn)
    python -m inference.predict --once           # single prediction, print, exit
    python -m inference.predict --report          # print performance report, exit
    python -m inference.predict --resolve         # resolve any due predictions, exit
"""
import argparse
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd

from common import config, db, features
from inference import model_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("predict")

_shutdown = asyncio.Event()


def _now_ms() -> int:
    return int(time.time() * 1000)


def get_latest_feature_row(conn, symbol: str, interval: str) -> Optional[pd.Series]:
    """Pulls just enough trailing history to compute a fully-populated
    feature row for the most recent closed candle."""
    n = features.min_candles_required()
    rows = db.fetch_klines(conn, symbol, interval, limit=n)
    if len(rows) < n:
        log.warning("Only %d candles available, need %d for a clean feature row", len(rows), n)
        return None
    df = pd.DataFrame(rows)
    feat_df = features.build_features(df)
    last = feat_df.iloc[-1]
    if last[features.feature_columns()].isna().any():
        log.warning("Latest feature row still has NaNs — not enough warm-up history yet")
        return None
    return last


def predict_row(artifact: dict, feature_row: pd.Series) -> dict:
    model = artifact["model"]
    cols = artifact["feature_columns"]
    X = feature_row[cols].to_frame().T
    proba = model.predict_proba(X)[0]
    class_names = artifact["class_names"]
    proba_map = dict(zip(class_names, proba.tolist()))
    predicted_class = class_names[int(proba.argmax())]
    return {"predicted_class": predicted_class, "proba": proba_map}


def run_prediction_cycle(artifact: dict) -> Optional[dict]:
    """Scores the latest closed candle if it hasn't been scored yet by
    this model version. Returns the prediction record, or None if there
    was nothing new to do."""
    conn = db.connect()
    try:
        symbol, interval = artifact["symbol"], artifact["interval"]
        horizon = artifact["horizon_candles"]
        feature_row = get_latest_feature_row(conn, symbol, interval)
        if feature_row is None:
            return None

        result = predict_row(artifact, feature_row)
        step_ms = feature_row["close_time"] - feature_row["open_time"] + 1
        made_at = int(feature_row["open_time"])
        target_time = made_at + horizon * int(step_ms)

        pred = {
            "symbol": symbol, "interval": interval, "made_at": made_at,
            "target_time": target_time, "horizon_candles": horizon,
            "predicted_class": result["predicted_class"],
            "prob_down": result["proba"].get("down", 0.0),
            "prob_flat": result["proba"].get("flat", 0.0),
            "prob_up": result["proba"].get("up", 0.0),
            "close_at_pred": float(feature_row["close"]),
            "model_version": artifact["version"],
        }
        pred_id = db.insert_prediction(conn, pred)
        pred["id"] = pred_id
        if pred_id:
            log.info("Prediction @ %s: %s (up=%.2f flat=%.2f down=%.2f)",
                      made_at, pred["predicted_class"], pred["prob_up"],
                      pred["prob_flat"], pred["prob_down"])
        return pred
    finally:
        conn.close()


def resolve_due_predictions(symbol: str, interval: str, threshold: float) -> int:
    """Fills in actual_class/actual_close for predictions whose target
    time has passed and for which we now have the actual candle."""
    conn = db.connect()
    resolved = 0
    try:
        due = db.unresolved_predictions(conn, symbol, interval, _now_ms())
        for pred in due:
            row = conn.execute(
                "SELECT close FROM klines WHERE symbol=? AND interval=? AND open_time=?",
                (symbol, interval, pred["target_time"]),
            ).fetchone()
            if row is None:
                continue  # collector hasn't stored that candle yet
            actual_close = row[0]
            fwd_return = actual_close / pred["close_at_pred"] - 1
            if fwd_return > threshold:
                actual_class = "up"
            elif fwd_return < -threshold:
                actual_class = "down"
            else:
                actual_class = "flat"
            db.resolve_prediction(conn, pred["id"], actual_class, actual_close)
            resolved += 1
        return resolved
    finally:
        conn.close()


def performance_report(symbol: str, interval: str, limit: int = 2000) -> dict:
    conn = db.connect()
    try:
        rows = db.recent_predictions(conn, symbol, interval, limit=limit)
    finally:
        conn.close()
    resolved = [r for r in rows if r["actual_class"] is not None]
    if not resolved:
        return {"n_resolved": 0, "message": "No resolved predictions yet"}

    correct = sum(1 for r in resolved if r["predicted_class"] == r["actual_class"])
    per_class = {}
    for cls in config.CLASS_NAMES:
        cls_preds = [r for r in resolved if r["predicted_class"] == cls]
        if cls_preds:
            cls_correct = sum(1 for r in cls_preds if r["actual_class"] == cls)
            per_class[cls] = {
                "n_predicted": len(cls_preds),
                "precision": cls_correct / len(cls_preds),
            }
    return {
        "n_resolved": len(resolved),
        "accuracy": correct / len(resolved),
        "per_class_precision": per_class,
        "latest_model_versions_seen": sorted({r["model_version"] for r in resolved})[-5:],
    }


async def _background_loop(artifact: dict):
    threshold = artifact["movement_threshold_pct"]
    while not _shutdown.is_set():
        try:
            await asyncio.to_thread(run_prediction_cycle, artifact)
            n = await asyncio.to_thread(
                resolve_due_predictions, artifact["symbol"], artifact["interval"], threshold
            )
            if n:
                log.info("Resolved %d prediction(s)", n)
        except Exception:
            log.exception("Prediction cycle failed, will retry next tick")
        try:
            await asyncio.wait_for(_shutdown.wait(), timeout=config.INFERENCE_POLL_SECONDS)
        except asyncio.TimeoutError:
            pass


def _build_app():
    from fastapi import FastAPI, HTTPException

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.artifact = model_registry.load_latest()
        log.info("Loaded model %s", app.state.artifact["_path"])
        task = asyncio.create_task(_background_loop(app.state.artifact))
        try:
            yield
        finally:
            _shutdown.set()
            await task

    app = FastAPI(title="BTC Inference Service", lifespan=lifespan)

    @app.get("/health")
    def health():
        a = app.state.artifact
        return {"status": "ok", "model_version": a["version"], "symbol": a["symbol"],
                 "interval": a["interval"], "horizon_candles": a["horizon_candles"]}

    @app.get("/predict/latest")
    def predict_latest():
        conn = db.connect()
        try:
            a = app.state.artifact
            rows = db.recent_predictions(conn, a["symbol"], a["interval"], limit=1)
        finally:
            conn.close()
        if not rows:
            raise HTTPException(status_code=404, detail="No predictions yet")
        return rows[0]

    @app.get("/predictions")
    def predictions(limit: int = 50):
        conn = db.connect()
        try:
            a = app.state.artifact
            return db.recent_predictions(conn, a["symbol"], a["interval"], limit=limit)
        finally:
            conn.close()

    @app.get("/performance")
    def performance():
        a = app.state.artifact
        return performance_report(a["symbol"], a["interval"])

    return app


def main():
    parser = argparse.ArgumentParser(description="BTC direction inference service")
    parser.add_argument("--once", action="store_true", help="Make one prediction and exit")
    parser.add_argument("--report", action="store_true", help="Print performance report and exit")
    parser.add_argument("--resolve", action="store_true", help="Resolve due predictions and exit")
    args = parser.parse_args()

    if args.once:
        artifact = model_registry.load_latest()
        pred = run_prediction_cycle(artifact)
        print(pred or "Nothing to predict yet (not enough warm-up data).")
        return

    if args.report:
        artifact = model_registry.load_latest()
        report = performance_report(artifact["symbol"], artifact["interval"])
        import json
        print(json.dumps(report, indent=2))
        return

    if args.resolve:
        artifact = model_registry.load_latest()
        n = resolve_due_predictions(artifact["symbol"], artifact["interval"],
                                      artifact["movement_threshold_pct"])
        print(f"Resolved {n} prediction(s)")
        return

    import uvicorn
    app = _build_app()
    uvicorn.run(app, host=config.INFERENCE_HOST, port=config.INFERENCE_PORT)


if __name__ == "__main__":
    main()
