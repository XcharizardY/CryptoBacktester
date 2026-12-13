"""Database management, candle persistence, and fetch logging."""

import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_VERSION = 2
LEGACY_EXCHANGE = "legacy"

_CANDLE_COLUMNS = (
    "exchange",
    "symbol",
    "timeframe",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
_FETCH_LOG_COLUMNS = ("exchange", "symbol", "timeframe", "start_ms", "end_ms", "fetched_at")


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _create_candles_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candles (
            exchange  TEXT NOT NULL,
            symbol    TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            open      REAL NOT NULL,
            high      REAL NOT NULL,
            low       REAL NOT NULL,
            close     REAL NOT NULL,
            volume    REAL NOT NULL,
            PRIMARY KEY (exchange, symbol, timeframe, timestamp)
        )
        """
    )


def _create_fetch_log_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fetch_log (
            exchange   TEXT NOT NULL,
            symbol     TEXT NOT NULL,
            timeframe  TEXT NOT NULL,
            start_ms   INTEGER NOT NULL,
            end_ms     INTEGER NOT NULL,
            fetched_at TEXT NOT NULL
        )
        """
    )


def _migrate_candles_table(conn: sqlite3.Connection) -> None:
    """Create the current candles table, quarantining exchange-blind v1 rows.

    A previous version could leave ``candles_legacy_v1`` behind if it crashed
    mid-migration. That staging table is recovered here so already-damaged
    databases still upgrade cleanly.
    """
    staging = "candles_legacy_v1"

    if _table_exists(conn, "candles") and "exchange" not in _table_columns(conn, "candles"):
        if _table_exists(conn, staging):
            # Keep both copies of the old exchange-blind data; the primary key
            # on the staging table removes duplicates.
            conn.execute(
                f"""
                INSERT OR IGNORE INTO {staging}
                    (symbol, timeframe, timestamp, open, high, low, close, volume)
                SELECT symbol, timeframe, timestamp, open, high, low, close, volume
                FROM candles
                """
            )
            conn.execute("DROP TABLE candles")
        else:
            conn.execute(f"ALTER TABLE candles RENAME TO {staging}")

    _create_candles_table(conn)

    if _table_exists(conn, staging):
        conn.execute(
            f"""
            INSERT OR IGNORE INTO candles
                (exchange, symbol, timeframe, timestamp, open, high, low, close, volume)
            SELECT ?, symbol, timeframe, timestamp, open, high, low, close, volume
            FROM {staging}
            """,
            (LEGACY_EXCHANGE,),
        )
        conn.execute(f"DROP TABLE {staging}")


def _migrate_fetch_log_table(conn: sqlite3.Connection) -> None:
    """Create the current fetch_log table, quarantining exchange-blind v1 rows.

    Like the candle migration, this recovers a staging table left by an earlier
    partial migration. Fetch logs have no primary key, so recovery compares all
    columns to avoid duplicating rows that were already copied.
    """
    staging = "fetch_log_legacy_v1"

    if _table_exists(conn, "fetch_log") and "exchange" not in _table_columns(conn, "fetch_log"):
        if _table_exists(conn, staging):
            conn.execute(
                f"""
                INSERT INTO {staging}
                    (symbol, timeframe, start_ms, end_ms, fetched_at)
                SELECT f.symbol, f.timeframe, f.start_ms, f.end_ms, f.fetched_at
                FROM fetch_log AS f
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM {staging} AS s
                    WHERE s.symbol = f.symbol
                      AND s.timeframe = f.timeframe
                      AND s.start_ms = f.start_ms
                      AND s.end_ms = f.end_ms
                      AND s.fetched_at = f.fetched_at
                )
                """
            )
            conn.execute("DROP TABLE fetch_log")
        else:
            conn.execute(f"ALTER TABLE fetch_log RENAME TO {staging}")

    _create_fetch_log_table(conn)

    if _table_exists(conn, staging):
        conn.execute(
            f"""
            INSERT INTO fetch_log
                (exchange, symbol, timeframe, start_ms, end_ms, fetched_at)
            SELECT ?, s.symbol, s.timeframe, s.start_ms, s.end_ms, s.fetched_at
            FROM {staging} AS s
            WHERE NOT EXISTS (
                SELECT 1
                FROM fetch_log AS f
                WHERE f.exchange = ?
                  AND f.symbol = s.symbol
                  AND f.timeframe = s.timeframe
                  AND f.start_ms = s.start_ms
                  AND f.end_ms = s.end_ms
                  AND f.fetched_at = s.fetched_at
            )
            """,
            (LEGACY_EXCHANGE, LEGACY_EXCHANGE),
        )
        conn.execute(f"DROP TABLE {staging}")


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Create the current schema and migrate exchange-blind v1 databases.

    Old databases had no exchange column. Their rows cannot be attributed to an
    exchange reliably, so they are quarantined under the ``legacy`` sentinel.
    ``--adopt-legacy-cache`` relabels them after the user confirms the source.
    Both tables and the schema version are updated in one immediate transaction
    so a crash at any point rolls the whole upgrade back.
    """
    row = conn.execute("PRAGMA user_version").fetchone()
    version = int(row[0]) if row is not None else 0
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema version {version} is newer than this package supports ({SCHEMA_VERSION})."
        )

    conn.execute("BEGIN IMMEDIATE")
    try:
        _migrate_candles_table(conn)
        _migrate_fetch_log_table(conn)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open or create a SQLite database connection with the required tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        _migrate_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def count_legacy_candles(conn: sqlite3.Connection) -> int:
    """Return the number of quarantined exchange-blind candle rows."""
    row = conn.execute("SELECT COUNT(*) FROM candles WHERE exchange = ?", (LEGACY_EXCHANGE,)).fetchone()
    return int(row[0]) if row is not None else 0


def adopt_legacy_cache(conn: sqlite3.Connection, target_exchange: str) -> tuple[int, int]:
    """Relabel quarantined legacy cache rows as a specific exchange.

    Existing target rows win key conflicts. Returns the number of adopted candle
    and fetch-log rows.
    """
    if target_exchange == LEGACY_EXCHANGE:
        raise ValueError("Cannot adopt legacy rows into the legacy sentinel.")

    with conn:
        before = conn.total_changes
        conn.execute(
            """
            INSERT OR IGNORE INTO candles
                (exchange, symbol, timeframe, timestamp, open, high, low, close, volume)
            SELECT ?, symbol, timeframe, timestamp, open, high, low, close, volume
            FROM candles
            WHERE exchange = ?
            """,
            (target_exchange, LEGACY_EXCHANGE),
        )
        adopted_candles = conn.total_changes - before

        before = conn.total_changes
        conn.execute(
            "UPDATE fetch_log SET exchange = ? WHERE exchange = ?",
            (target_exchange, LEGACY_EXCHANGE),
        )
        adopted_logs = conn.total_changes - before

        conn.execute("DELETE FROM candles WHERE exchange = ?", (LEGACY_EXCHANGE,))

    return adopted_candles, adopted_logs


def save_candles(
    conn: sqlite3.Connection,
    exchange: str,
    symbol: str,
    timeframe: str,
    rows: Iterable[Sequence[float]],
) -> int:
    """Insert or update candles and return the number of rows written.

    Upserting is intentional: a bar may have been cached by an older version
    while it was still forming. Re-fetching it must replace the provisional
    OHLCV values instead of silently ignoring the final values.
    """
    before = conn.total_changes
    conn.executemany(
        """
        INSERT INTO candles
            (exchange, symbol, timeframe, timestamp, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (exchange, symbol, timeframe, timestamp) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            volume = excluded.volume
        """,
        [(exchange, symbol, timeframe, *row) for row in rows],
    )
    conn.commit()
    return conn.total_changes - before


def delete_candles_from(
    conn: sqlite3.Connection,
    exchange: str,
    symbol: str,
    timeframe: str,
    start_ms: int,
) -> int:
    """Delete cached candles whose opening timestamp is at or after start_ms."""
    before = conn.total_changes
    conn.execute(
        """
        DELETE FROM candles
        WHERE exchange = ? AND symbol = ? AND timeframe = ? AND timestamp >= ?
        """,
        (exchange, symbol, timeframe, start_ms),
    )
    conn.commit()
    return conn.total_changes - before


def log_fetch(
    conn: sqlite3.Connection,
    exchange: str,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> None:
    """Record a completed fetch request in the fetch_log table."""
    conn.execute(
        """
        INSERT INTO fetch_log (exchange, symbol, timeframe, start_ms, end_ms, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (exchange, symbol, timeframe, start_ms, end_ms, datetime.now(UTC).isoformat()),
    )
    conn.commit()


def get_fetch_logs(
    conn: sqlite3.Connection,
    exchange: str | None = None,
    symbol: str | None = None,
    timeframe: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve historical fetch records, optionally filtered by exchange, symbol, and timeframe."""
    query = "SELECT exchange, symbol, timeframe, start_ms, end_ms, fetched_at FROM fetch_log"
    params: list[Any] = []
    conditions: list[str] = []

    if exchange:
        conditions.append("exchange = ?")
        params.append(exchange)
    if symbol:
        conditions.append("symbol = ?")
        params.append(symbol)
    if timeframe:
        conditions.append("timeframe = ?")
        params.append(timeframe)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY fetched_at DESC"

    if limit is not None:
        query += f" LIMIT {int(limit)}"

    cursor = conn.execute(query, params)
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def get_last_fetch(
    conn: sqlite3.Connection,
    exchange: str | None = None,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> dict[str, Any] | None:
    """Retrieve the most recent fetch record for a given exchange, symbol and timeframe."""
    records = get_fetch_logs(conn, exchange=exchange, symbol=symbol, timeframe=timeframe, limit=1)
    return records[0] if records else None


def _cached_timestamps(
    conn: sqlite3.Connection,
    exchange: str,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> list[int]:
    """Return all cached timestamps for an exchange, symbol and timeframe in the given range."""
    rows = conn.execute(
        """
        SELECT timestamp
        FROM candles
        WHERE exchange = ? AND symbol = ? AND timeframe = ? AND timestamp >= ? AND timestamp < ?
        ORDER BY timestamp ASC
        """,
        (exchange, symbol, timeframe, start_ms, end_ms),
    ).fetchall()
    return [int(row[0]) for row in rows]


def load_candles(
    conn: sqlite3.Connection,
    exchange: str,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Load cached candles from SQLite into a DataFrame indexed by UTC timestamp."""
    df = pd.read_sql_query(
        """
        SELECT timestamp, open, high, low, close, volume
        FROM candles
        WHERE exchange = ? AND symbol = ? AND timeframe = ? AND timestamp >= ? AND timestamp < ?
        ORDER BY timestamp ASC
        """,
        conn,
        params=(exchange, symbol, timeframe, start_ms, end_ms),
    )
    if df.empty:
        df = pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], tz="UTC"),
        )
        df.index.name = "timestamp"
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp")
