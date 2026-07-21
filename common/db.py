"""
SQLite storage layer shared by the collector, trainer, and inference
scripts.

WAL mode is used so the collector can keep writing new candles while the
inference script reads concurrently on the same machine, without either
side blocking the other.
"""
import contextlib
import sqlite3
from pathlib import Path
from typing import Iterable, Optional, Sequence

from common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS klines (
    symbol          TEXT NOT NULL,
    interval        TEXT NOT NULL,
    open_time       INTEGER NOT NULL,   -- ms since epoch, candle open
    open            REAL NOT NULL,
    high            REAL NOT NULL,
    low             REAL NOT NULL,
    close           REAL NOT NULL,
    volume          REAL NOT NULL,
    close_time      INTEGER NOT NULL,
    quote_volume    REAL NOT NULL,
    trades          INTEGER NOT NULL,
    taker_buy_base  REAL NOT NULL,
    taker_buy_quote REAL NOT NULL,
    PRIMARY KEY (symbol, interval, open_time)
);

CREATE INDEX IF NOT EXISTS idx_klines_time
    ON klines (symbol, interval, open_time);

CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol          TEXT NOT NULL,
    interval        TEXT NOT NULL,
    made_at         INTEGER NOT NULL,     -- ms epoch, when prediction was made
    target_time     INTEGER NOT NULL,     -- ms epoch, open_time + horizon candles
    horizon_candles INTEGER NOT NULL,
    predicted_class TEXT NOT NULL,        -- 'down' | 'flat' | 'up'
    prob_down       REAL NOT NULL,
    prob_flat       REAL NOT NULL,
    prob_up         REAL NOT NULL,
    close_at_pred   REAL NOT NULL,
    model_version   TEXT NOT NULL,
    actual_class    TEXT,                 -- filled in once target_time has passed
    actual_close    REAL
);

CREATE INDEX IF NOT EXISTS idx_predictions_target
    ON predictions (symbol, interval, target_time);

CREATE UNIQUE INDEX IF NOT EXISTS idx_predictions_unique
    ON predictions (symbol, interval, made_at, horizon_candles, model_version);
"""

KLINE_COLUMNS = [
    "symbol", "interval", "open_time", "open", "high", "low", "close",
    "volume", "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote",
]


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


@contextlib.contextmanager
def get_conn(db_path: Optional[Path] = None):
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def insert_klines(conn: sqlite3.Connection, rows: Iterable[Sequence]) -> int:
    """rows: iterable of tuples matching KLINE_COLUMNS order. Idempotent —
    re-inserting an already-stored candle (same symbol/interval/open_time)
    is a no-op, so it's safe to call with overlapping ranges."""
    rows = list(rows)
    if not rows:
        return 0
    placeholders = ",".join(["?"] * len(KLINE_COLUMNS))
    sql = f"INSERT OR IGNORE INTO klines ({','.join(KLINE_COLUMNS)}) VALUES ({placeholders})"
    cur = conn.executemany(sql, rows)
    conn.commit()
    return cur.rowcount


def latest_open_time(conn: sqlite3.Connection, symbol: str, interval: str) -> Optional[int]:
    row = conn.execute(
        "SELECT MAX(open_time) FROM klines WHERE symbol=? AND interval=?",
        (symbol, interval),
    ).fetchone()
    return row[0] if row and row[0] is not None else None


def fetch_klines(conn: sqlite3.Connection, symbol: str, interval: str,
                  limit: Optional[int] = None, since_open_time: Optional[int] = None):
    """Returns rows ordered oldest -> newest. If limit is given without
    since_open_time, returns the most recent `limit` candles (still in
    ascending order)."""
    if limit is not None and since_open_time is None:
        sql = ("SELECT * FROM (SELECT * FROM klines WHERE symbol=? AND interval=? "
               "ORDER BY open_time DESC LIMIT ?) ORDER BY open_time ASC")
        params = [symbol, interval, int(limit)]
    else:
        sql = "SELECT * FROM klines WHERE symbol=? AND interval=?"
        params = [symbol, interval]
        if since_open_time is not None:
            sql += " AND open_time >= ?"
            params.append(since_open_time)
        sql += " ORDER BY open_time ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
    cur = conn.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def row_count(conn: sqlite3.Connection, symbol: str, interval: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM klines WHERE symbol=? AND interval=?", (symbol, interval)
    ).fetchone()
    return row[0] if row else 0


def insert_prediction(conn: sqlite3.Connection, pred: dict) -> int:
    cols = [
        "symbol", "interval", "made_at", "target_time", "horizon_candles",
        "predicted_class", "prob_down", "prob_flat", "prob_up",
        "close_at_pred", "model_version",
    ]
    sql = (f"INSERT OR IGNORE INTO predictions ({','.join(cols)}) "
           f"VALUES ({','.join('?' * len(cols))})")
    cur = conn.execute(sql, [pred[c] for c in cols])
    conn.commit()
    return cur.lastrowid


def unresolved_predictions(conn: sqlite3.Connection, symbol: str, interval: str, now_ms: int):
    cur = conn.execute(
        "SELECT * FROM predictions WHERE symbol=? AND interval=? "
        "AND actual_class IS NULL AND target_time <= ?",
        (symbol, interval, now_ms),
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def resolve_prediction(conn: sqlite3.Connection, pred_id: int, actual_class: str, actual_close: float):
    conn.execute(
        "UPDATE predictions SET actual_class=?, actual_close=? WHERE id=?",
        (actual_class, actual_close, pred_id),
    )
    conn.commit()


def recent_predictions(conn: sqlite3.Connection, symbol: str, interval: str, limit: int = 50):
    cur = conn.execute(
        "SELECT * FROM predictions WHERE symbol=? AND interval=? "
        "ORDER BY made_at DESC LIMIT ?",
        (symbol, interval, limit),
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]
