"""
Minimal Binance public REST client — just the /klines endpoint, which is
all this project needs. No API key required (public market data).
"""
import time
from typing import List, Optional

import httpx

from common import config

KLINES_ENDPOINT = "/api/v3/klines"
MAX_LIMIT = 1000  # Binance's per-request cap for klines


def raw_to_row(symbol: str, interval: str, raw: list) -> tuple:
    """Binance kline array shape:
    [ open_time, open, high, low, close, volume, close_time, quote_volume,
      trades, taker_buy_base, taker_buy_quote, ignore ]
    """
    return (
        symbol, interval,
        int(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]), float(raw[4]),
        float(raw[5]), int(raw[6]), float(raw[7]), int(raw[8]),
        float(raw[9]), float(raw[10]),
    )


def fetch_klines(symbol: str, interval: str, start_time_ms: Optional[int] = None,
                  end_time_ms: Optional[int] = None, limit: int = MAX_LIMIT,
                  client: Optional[httpx.Client] = None) -> List[tuple]:
    """Single request, up to `limit` (max 1000) candles. Returns rows in
    the tuple shape expected by common.db.insert_klines."""
    params = {"symbol": symbol, "interval": interval, "limit": min(limit, MAX_LIMIT)}
    if start_time_ms is not None:
        params["startTime"] = int(start_time_ms)
    if end_time_ms is not None:
        params["endTime"] = int(end_time_ms)

    owns_client = client is None
    client = client or httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS)
    try:
        last_exc = None
        for attempt in range(config.HTTP_MAX_RETRIES):
            try:
                resp = client.get(f"{config.BINANCE_BASE_URL}{KLINES_ENDPOINT}", params=params)
                if resp.status_code == 429 or resp.status_code == 418:
                    # rate limited / banned — back off hard and respect Retry-After if present
                    wait = float(resp.headers.get("Retry-After", 2 ** attempt))
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                raw_rows = resp.json()
                return [raw_to_row(symbol, interval, r) for r in raw_rows]
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"Failed to fetch klines after {config.HTTP_MAX_RETRIES} attempts") from last_exc
    finally:
        if owns_client:
            client.close()


def interval_to_ms(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    multipliers = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    if unit not in multipliers:
        raise ValueError(f"Unsupported interval unit in '{interval}'")
    return value * multipliers[unit]


def fetch_klines_range(symbol: str, interval: str, start_time_ms: int,
                        end_time_ms: Optional[int] = None,
                        client: Optional[httpx.Client] = None) -> List[tuple]:
    """Paginates through /klines to cover [start_time_ms, end_time_ms],
    handling the 1000-candle-per-request limit. end_time_ms defaults to now."""
    end_time_ms = end_time_ms if end_time_ms is not None else int(time.time() * 1000)
    step_ms = interval_to_ms(interval)
    owns_client = client is None
    client = client or httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS)
    all_rows: List[tuple] = []
    try:
        cursor = start_time_ms
        while cursor < end_time_ms:
            batch = fetch_klines(symbol, interval, start_time_ms=cursor,
                                  end_time_ms=end_time_ms, limit=MAX_LIMIT, client=client)
            if not batch:
                break
            all_rows.extend(batch)
            last_open_time = batch[-1][2]  # index 2 = open_time in the row tuple
            next_cursor = last_open_time + step_ms
            if next_cursor <= cursor:  # safety against infinite loop
                break
            cursor = next_cursor
            if len(batch) < MAX_LIMIT:
                break
    finally:
        if owns_client:
            client.close()
    return all_rows
