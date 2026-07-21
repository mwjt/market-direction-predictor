"""
Data collector — meant to run continuously (systemd service) on the
always-on low-power box.

What it does:
  1. On startup, backfills any gap between the last stored candle and now
     (or the last BACKFILL_DAYS_IF_EMPTY days, if the DB is empty).
  2. Polls Binance for newly-closed candles and appends them to SQLite.
  3. Serves a small HTTP API (FastAPI) so other machines — e.g. the
     training workstation — can pull a digest of current data over the
     network without needing direct DB/file access.

Run with:
    uvicorn collector.collector:app --host 0.0.0.0 --port 8000

or just:
    python -m collector.collector
"""
import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from common import binance_client, config, db

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("collector")

_shutdown = asyncio.Event()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _backfill_sync():
    """Blocking backfill logic, run in a thread so it doesn't stall the
    event loop / API on first startup when a lot of history is missing."""
    conn = db.connect()
    try:
        latest = db.latest_open_time(conn, config.SYMBOL, config.KLINE_INTERVAL)
        if latest is None:
            start = _now_ms() - config.BACKFILL_DAYS_IF_EMPTY * 86_400_000
            log.info("DB empty — backfilling last %s days", config.BACKFILL_DAYS_IF_EMPTY)
        else:
            step_ms = binance_client.interval_to_ms(config.KLINE_INTERVAL)
            start = latest + step_ms
            log.info("Backfilling from last stored candle at %s", latest)

        with httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS) as client:
            rows = binance_client.fetch_klines_range(
                config.SYMBOL, config.KLINE_INTERVAL, start_time_ms=start, client=client
            )
        inserted = db.insert_klines(conn, rows)
        log.info("Backfill complete: fetched %d candles, inserted %d new", len(rows), inserted)
    finally:
        conn.close()


async def _poll_loop():
    """Every POLL_SECONDS, check for and store any newly-closed candle(s).
    Fetches the last few candles (not just one) each time so a missed
    poll (e.g. transient network blip) self-heals on the next tick."""
    step_ms = binance_client.interval_to_ms(config.KLINE_INTERVAL)
    async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT_SECONDS) as client:
        while not _shutdown.is_set():
            try:
                resp = await client.get(
                    f"{config.BINANCE_BASE_URL}{binance_client.KLINES_ENDPOINT}",
                    params={"symbol": config.SYMBOL, "interval": config.KLINE_INTERVAL, "limit": 5},
                )
                resp.raise_for_status()
                raw_rows = resp.json()
                rows = [binance_client.raw_to_row(config.SYMBOL, config.KLINE_INTERVAL, r) for r in raw_rows]

                def _store():
                    conn = db.connect()
                    try:
                        return db.insert_klines(conn, rows)
                    finally:
                        conn.close()

                inserted = await asyncio.to_thread(_store)
                if inserted:
                    log.info("Stored %d new candle(s), latest open_time=%s", inserted, rows[-1][2])
            except Exception:
                log.exception("Poll iteration failed, will retry next tick")

            try:
                await asyncio.wait_for(_shutdown.wait(), timeout=config.POLL_SECONDS)
            except asyncio.TimeoutError:
                pass
    _ = step_ms  # reserved for future use (e.g. adaptive polling)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if config.BACKFILL_ON_START:
        await asyncio.to_thread(_backfill_sync)
    task = asyncio.create_task(_poll_loop())
    log.info("Collector started for %s @ %s", config.SYMBOL, config.KLINE_INTERVAL)
    try:
        yield
    finally:
        _shutdown.set()
        await task


app = FastAPI(title="BTC Data Collector", lifespan=lifespan)


@app.get("/health")
def health():
    conn = db.connect()
    try:
        latest = db.latest_open_time(conn, config.SYMBOL, config.KLINE_INTERVAL)
        count = db.row_count(conn, config.SYMBOL, config.KLINE_INTERVAL)
    finally:
        conn.close()
    staleness_ms = None if latest is None else _now_ms() - latest
    return {
        "status": "ok",
        "symbol": config.SYMBOL,
        "interval": config.KLINE_INTERVAL,
        "row_count": count,
        "latest_open_time": latest,
        "staleness_seconds": None if staleness_ms is None else round(staleness_ms / 1000, 1),
    }


@app.get("/digest")
def digest():
    """Summary snapshot useful for a remote training/monitoring machine:
    current price, short-term moves, and DB coverage — without shipping
    the whole dataset."""
    conn = db.connect()
    try:
        rows = db.fetch_klines(conn, config.SYMBOL, config.KLINE_INTERVAL, limit=1440)  # ~1 day at 1m
    finally:
        conn.close()
    if not rows:
        raise HTTPException(status_code=503, detail="No data collected yet")

    latest = rows[-1]
    price = latest["close"]

    def _pct_change_over(n_candles):
        if len(rows) <= n_candles:
            return None
        ref = rows[-1 - n_candles]["close"]
        return round((price / ref - 1) * 100, 4)

    return {
        "symbol": config.SYMBOL,
        "interval": config.KLINE_INTERVAL,
        "as_of_open_time": latest["open_time"],
        "price": price,
        "change_pct_5c": _pct_change_over(5),
        "change_pct_15c": _pct_change_over(15),
        "change_pct_60c": _pct_change_over(60),
        "change_pct_1440c": _pct_change_over(1440),
        "volume_last_candle": latest["volume"],
        "candles_in_window": len(rows),
        "oldest_open_time_in_window": rows[0]["open_time"],
    }


@app.get("/klines")
def klines(limit: int = 500):
    if limit > 5000:
        raise HTTPException(status_code=400, detail="limit too large (max 5000)")
    conn = db.connect()
    try:
        rows = db.fetch_klines(conn, config.SYMBOL, config.KLINE_INTERVAL, limit=limit)
    finally:
        conn.close()
    return JSONResponse(rows)


def main():
    import uvicorn
    uvicorn.run(app, host=config.COLLECTOR_HOST, port=config.COLLECTOR_PORT)


if __name__ == "__main__":
    main()
