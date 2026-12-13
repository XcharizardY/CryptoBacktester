import math
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import crypto_backtester.db as db_module
from crypto_backtester.constants import _date_to_ms
from crypto_backtester.db import (
    LEGACY_EXCHANGE,
    SCHEMA_VERSION,
    adopt_legacy_cache,
    count_legacy_candles,
    delete_candles_from,
    get_connection,
    get_fetch_logs,
    get_last_fetch,
    load_candles,
    log_fetch,
    save_candles,
)

BASE_MS = _date_to_ms("2024-01-01")
STEP_MS = 3_600_000


def _create_v1_database(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE candles (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE fetch_log (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                fetched_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("BTC/USDT", "1h", BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0),
        )
        conn.execute(
            "INSERT INTO fetch_log VALUES (?, ?, ?, ?, ?)",
            ("BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS, "2024-01-01T00:00:00+00:00"),
        )
        conn.commit()
    finally:
        conn.close()


def test_save_candles_upserts_existing_row(conn: sqlite3.Connection) -> None:
    row = [BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0]
    assert save_candles(conn, "binance", "BTC/USDT", "1h", [row]) == 1

    updated = [BASE_MS, 100.0, 101.0, 99.0, 100.5, 999.0]
    assert save_candles(conn, "binance", "BTC/USDT", "1h", [updated]) == 1

    df = load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
    assert len(df) == 1
    assert float(df["volume"].iloc[0]) == 999.0


def test_delete_candles_from(conn: sqlite3.Connection) -> None:
    rows = [
        [BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0],
        [BASE_MS + STEP_MS, 101.0, 102.0, 100.0, 101.5, 1.0],
        [BASE_MS + 2 * STEP_MS, 102.0, 103.0, 101.0, 102.5, 1.0],
    ]
    save_candles(conn, "binance", "BTC/USDT", "1h", rows)

    assert delete_candles_from(conn, "binance", "BTC/USDT", "1h", BASE_MS + STEP_MS) == 2
    df = load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + 3 * STEP_MS)
    assert list(df.index) == [pd.Timestamp(BASE_MS, unit="ms", tz="UTC")]


def test_load_candles_empty_result_has_expected_shape(conn: sqlite3.Connection) -> None:
    df = load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
    assert df.empty
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is not None


def test_fetch_log_roundtrip(conn: sqlite3.Connection) -> None:
    log_fetch(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
    log_fetch(conn, "kraken", "ETH/USDT", "1d", BASE_MS, BASE_MS + 2 * STEP_MS)

    all_records = get_fetch_logs(conn)
    assert len(all_records) == 2

    btc_records = get_fetch_logs(conn, symbol="BTC/USDT")
    assert len(btc_records) == 1
    assert btc_records[0]["symbol"] == "BTC/USDT"
    assert btc_records[0]["exchange"] == "binance"

    last = get_last_fetch(conn, exchange="kraken", symbol="ETH/USDT", timeframe="1d")
    assert last is not None
    assert last["timeframe"] == "1d"
    assert last["start_ms"] == BASE_MS

    assert get_fetch_logs(conn, exchange="binance")[0]["exchange"] == "binance"


def test_connection_creates_parent_directory(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "market.db"
    connection = get_connection(db_path)
    try:
        assert db_path.exists()
    finally:
        connection.close()


def test_load_candles_values_are_finite(conn: sqlite3.Connection) -> None:
    save_candles(conn, "binance", "BTC/USDT", "1h", [[BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0]])
    df = load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
    assert math.isfinite(float(df["close"].iloc[0]))


def test_same_symbol_is_isolated_per_exchange(conn: sqlite3.Connection) -> None:
    save_candles(conn, "binance", "BTC/USDT", "1h", [[BASE_MS, 100.0, 101.0, 99.0, 100.0, 1.0]])
    save_candles(conn, "kraken", "BTC/USDT", "1h", [[BASE_MS, 200.0, 201.0, 199.0, 200.0, 2.0]])

    binance = load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
    kraken = load_candles(conn, "kraken", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)

    assert float(binance["close"].iloc[0]) == 100.0
    assert float(kraken["close"].iloc[0]) == 200.0
    assert get_last_fetch(conn, exchange="kraken", symbol="BTC/USDT") is None

    assert delete_candles_from(conn, "binance", "BTC/USDT", "1h", BASE_MS) == 1
    assert load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS).empty
    assert len(load_candles(conn, "kraken", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)) == 1


def test_v1_schema_is_migrated_and_quarantined(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_v1_database(db_path)

    connection = get_connection(db_path)
    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        assert version == SCHEMA_VERSION
        assert count_legacy_candles(connection) == 1
        assert load_candles(connection, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS).empty
        legacy = load_candles(connection, LEGACY_EXCHANGE, "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
        assert float(legacy["close"].iloc[0]) == 100.5
        logs = get_fetch_logs(connection, exchange=LEGACY_EXCHANGE)
        assert len(logs) == 1
    finally:
        connection.close()


def test_failed_migration_rolls_back_after_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "legacy.db"
    _create_v1_database(db_path)
    real_create = db_module._create_candles_table

    def fail(_: sqlite3.Connection) -> None:
        raise RuntimeError("simulated crash after rename")

    monkeypatch.setattr(db_module, "_create_candles_table", fail)
    with pytest.raises(RuntimeError, match="simulated crash"):
        get_connection(db_path)

    raw = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in raw.execute("PRAGMA table_info(candles)").fetchall()}
        assert "exchange" not in columns
        assert raw.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 1
        tables = {
            str(row[0])
            for row in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert "candles_legacy_v1" not in tables
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    monkeypatch.setattr(db_module, "_create_candles_table", real_create)
    connection = get_connection(db_path)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert count_legacy_candles(connection) == 1
    finally:
        connection.close()


def test_failed_fetch_log_migration_rolls_back_candles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "legacy.db"
    _create_v1_database(db_path)
    real_migrate = db_module._migrate_fetch_log_table

    def fail(_: sqlite3.Connection) -> None:
        raise RuntimeError("simulated fetch-log failure")

    monkeypatch.setattr(db_module, "_migrate_fetch_log_table", fail)
    with pytest.raises(RuntimeError, match="simulated fetch-log failure"):
        get_connection(db_path)

    raw = sqlite3.connect(db_path)
    try:
        candle_columns = {row[1] for row in raw.execute("PRAGMA table_info(candles)").fetchall()}
        log_columns = {row[1] for row in raw.execute("PRAGMA table_info(fetch_log)").fetchall()}
        assert "exchange" not in candle_columns
        assert "exchange" not in log_columns
        assert raw.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 1
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    monkeypatch.setattr(db_module, "_migrate_fetch_log_table", real_migrate)
    connection = get_connection(db_path)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert len(get_fetch_logs(connection, exchange=LEGACY_EXCHANGE)) == 1
    finally:
        connection.close()


def test_partial_migration_recovers_staging_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "partial.db"
    raw = sqlite3.connect(db_path)
    try:
        raw.execute(
            """
            CREATE TABLE candles_legacy_v1 (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
            """
        )
        raw.execute(
            "INSERT INTO candles_legacy_v1 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("BTC/USDT", "1h", BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0),
        )
        raw.execute(
            """
            CREATE TABLE fetch_log_legacy_v1 (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                fetched_at TEXT NOT NULL
            )
            """
        )
        raw.execute(
            "INSERT INTO fetch_log_legacy_v1 VALUES (?, ?, ?, ?, ?)",
            ("BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS, "2024-01-01T00:00:00+00:00"),
        )
        raw.commit()
    finally:
        raw.close()

    connection = get_connection(db_path)
    try:
        assert count_legacy_candles(connection) == 1
        legacy = load_candles(connection, LEGACY_EXCHANGE, "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
        assert float(legacy["close"].iloc[0]) == 100.5
        assert len(get_fetch_logs(connection, exchange=LEGACY_EXCHANGE)) == 1
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert "candles_legacy_v1" not in tables
        assert "fetch_log_legacy_v1" not in tables
    finally:
        connection.close()


def test_adopt_legacy_cache_relabels_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_v1_database(db_path)

    connection = get_connection(db_path)
    try:
        adopted, logs = adopt_legacy_cache(connection, "binance")
        assert adopted == 1
        assert logs == 1
        assert count_legacy_candles(connection) == 0

        df = load_candles(connection, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
        assert float(df["close"].iloc[0]) == 100.5
        assert get_fetch_logs(connection, exchange="binance")
    finally:
        connection.close()


def test_partial_migration_preserves_exchange_scoped_candles(tmp_path: Path) -> None:
    db_path = tmp_path / "hybrid.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE candles (
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (exchange, symbol, timeframe, timestamp)
            )
            """
        )
        conn.execute(
            "INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("binance", "BTC/USDT", "1h", BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0),
        )
        conn.execute(
            """
            CREATE TABLE fetch_log (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                fetched_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO fetch_log VALUES (?, ?, ?, ?, ?)",
            ("BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS, "2024-01-01T00:00:00+00:00"),
        )
        conn.commit()
    finally:
        conn.close()

    connection = get_connection(db_path)
    try:
        assert count_legacy_candles(connection) == 0
        df = load_candles(connection, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
        assert float(df["close"].iloc[0]) == 100.5

        assert get_fetch_logs(connection, exchange="binance") == []
        legacy_logs = get_fetch_logs(connection, exchange=LEGACY_EXCHANGE)
        assert len(legacy_logs) == 1

        adopted_candles, adopted_logs = adopt_legacy_cache(connection, "binance")
        assert adopted_candles == 0
        assert adopted_logs == 1
        assert get_fetch_logs(connection, exchange="binance")
    finally:
        connection.close()


def test_adopt_legacy_cache_preserves_existing_target_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_v1_database(db_path)

    connection = get_connection(db_path)
    try:
        save_candles(connection, "binance", "BTC/USDT", "1h", [[BASE_MS, 1.0, 2.0, 0.5, 1.5, 9.0]])
        adopted, _ = adopt_legacy_cache(connection, "binance")
        assert adopted == 0

        df = load_candles(connection, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + STEP_MS)
        assert float(df["close"].iloc[0]) == 1.5
        assert count_legacy_candles(connection) == 0
    finally:
        connection.close()
