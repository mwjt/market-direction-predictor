# Market direction predictor

Three independent pieces sharing one `common/` library:

| Piece | Runs on | Purpose |
|---|---|---|
| `collector/collector.py` | low-power miniPC | Polls Binance, stores candles in SQLite, serves a `/digest` over HTTP |
| `training/train.py` | workstation | Downloads/loads history, engineers features, trains a LightGBM direction classifier, saves a versioned model |
| `inference/predict.py` | low-power miniPC | Loads the latest model, scores each new candle, tracks accuracy, serves predictions over HTTP |

Everything is plain Python + SQLite — no external DB server, no GPU required anywhere in this pipeline.

## What the model predicts

Direction only, as you specified: for each closed candle, whether price will be **up / down / flat**
`HORIZON_CANDLES` candles later, where "flat" means the move was smaller than `MOVEMENT_THRESHOLD_PCT`.
Defaults: 1-minute candles, 15-candle horizon (15 min ahead), 0.15% flat threshold — all tunable in
`common/config.py` or via environment variables (see that file for the full list).

**Being upfront about difficulty**: short-horizon crypto direction prediction from OHLCV alone is a hard,
close-to-efficient-market problem. Don't expect the model to reliably beat the majority-class baseline by a
huge margin, and don't wire this into real trading decisions without a lot more validation, walk-forward
testing, and probably additional data sources (order book, funding rates, on-chain, sentiment, etc.). The
`training/train.py` report always includes the majority-class baseline next to the model's accuracy so you
can see honestly whether it's adding anything.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Everything reads config from `common/config.py`, overridable via env vars (e.g. `BTC_SYMBOL=ETHUSDT`,
`BTC_HORIZON_CANDLES=30`). Data/model/report directories are created automatically under the project root
(`data/`, `models/`, `reports/`), also overridable (`BTC_DATA_DIR` etc. — see config.py).

## 1. Collector (miniPC)

```bash
python -m collector.collector
```

On first run it backfills the last `BTC_BACKFILL_DAYS_IF_EMPTY` (30 by default) days of 1-minute candles,
then polls every `BTC_POLL_SECONDS` (10s default) for newly-closed candles. Endpoints:

- `GET /health` — status, row count, staleness
- `GET /digest` — current price + short-term % change over several windows, meant for a quick remote check
- `GET /klines?limit=500` — raw recent candles, if the training machine wants to pull live data directly
  instead of (or in addition to) downloading its own history

See `deploy/btc-collector.service` for a systemd unit.

## 2. Training (workstation)

```bash
python -m training.train                                   # sane defaults
python -m training.train --history-days 365 --horizon 30    # override horizon/history
python -m training.train --source local                     # once the collector has enough live data
```

`--source` controls where data comes from:
- `api` (download historical klines from Binance, cached locally so re-runs are incremental)
- `local` (only whatever `collector.py` has stored — copy `data/market.db` over from the miniPC, or point
  `--local-db` at it over a mounted/synced path)
- `both` (default — merges the two; more data, no downside)

Early on you won't have much collected data, which is exactly why `--source api` (or `both`) exists — it
downloads real Binance history so you're not stuck waiting for the collector to accumulate months of data
before the first model is trainable. As the collector runs longer, re-running training periodically (a
weekly cron job, say) with `--source both` naturally blends in the freshly collected data.

Each run:
1. Builds features (`common/features.py` — returns, moving averages, RSI, MACD, Bollinger Bands, ATR,
   candle shape, volume z-score, time-of-day/week) — identical code path used at inference time, so there's
   no train/serve skew.
2. Does a **chronological** train/val/test split with an embargo gap around each boundary (the label looks
   `horizon` candles into the future, so naive random splitting would leak information across the boundary).
3. Trains a LightGBM multiclass classifier with class-balanced sample weights and early stopping.
4. Evaluates on the held-out test set (classification report, confusion matrix, accuracy vs. majority-class
   baseline) and saves the report to `reports/train_report_<version>.json`.
5. Saves the model (LightGBM model + feature list + all metadata bundled together) to
   `models/btc_model_..._<version>.joblib`, and updates `models/latest.txt` to point at it.

Copy (or `rsync`) the `models/` directory over to the miniPC after each training run — `inference/predict.py`
always picks up whatever `models/latest.txt` points to.

```bash
rsync -av models/ miniPC:/opt/btc_predictor/models/
```

## 3. Inference (miniPC)

```bash
python -m inference.predict                # serves on :8001 by default
python -m inference.predict --once          # one prediction, printed, no server
python -m inference.predict --report        # accuracy report so far, printed, no server
```

While serving, it scores each newly-closed candle, stores the prediction, and — once enough time has passed
for the outcome to be known — resolves earlier predictions against what actually happened, so you can watch
real accuracy accumulate. Endpoints:

- `GET /health`
- `GET /predict/latest` — most recent prediction
- `GET /predictions?limit=50` — history
- `GET /performance` — accuracy / per-class precision over all resolved predictions so far

See `deploy/btc-inference.service` for a systemd unit (depends on the collector service, same DB).

## Retraining over time

Nothing here auto-retrains — that's intentionally a manual/cron step so you can look at each report before
promoting a new model. A reasonable pattern once you're comfortable with it:

```cron
# weekly, 3am Sunday, on the training workstation
0 3 * * 0 cd /path/to/btc_predictor && .venv/bin/python -m training.train --source both && rsync -av models/ miniPC:/opt/btc_predictor/models/
```
