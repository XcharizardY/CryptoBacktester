import sqlite3
from datetime import UTC, datetime

import pandas as pd
import pytest

from crypto_backtester.constants import _date_to_ms
from crypto_backtester.db import get_last_fetch, load_candles, save_candles
from crypto_backtester.download import (
    _missing_ranges,
    delete_unclosed_candles,
    fetch_and_cache,
    find_gaps,
    get_last_closed_bar_close_ts,
    get_next_timestamp,
    get_prev_timestamp,
    get_warmup_start,
    is_candle_closed,
    resolve_end_ms,
)
from tests.helpers import BASE_MS, DAY_MS, HOUR_MS, FakeExchange, make_rows


def month_ms(year: int, month: int) -> int:
    return int(datetime(year, month, 1, tzinfo=UTC).timestamp() * 1000)


def test_fetches_all_pages_when_exchange_returns_short_pages(conn: sqlite3.Connection) -> None:
    candles = make_rows(BASE_MS, 2000)
    exchange = FakeExchange(candles, page_size=500)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 2000 * HOUR_MS,
        max_retries=1,
        now_ms=BASE_MS + 3000 * HOUR_MS,
    )

    count = conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
    assert count == 2000
    assert exchange.calls == 4


def test_short_page_midrange_does_not_stop_download(conn: sqlite3.Connection) -> None:
    candles = make_rows(BASE_MS, 1200)
    exchange = FakeExchange(candles, page_size=300)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 1200 * HOUR_MS,
        max_retries=1,
        now_ms=BASE_MS + 2000 * HOUR_MS,
    )

    count = conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
    assert count == 1200
    assert exchange.calls == 4


def test_still_forming_candle_is_not_saved(conn: sqlite3.Connection) -> None:
    now_ms = BASE_MS + HOUR_MS + 30 * 60 * 1000
    exchange = FakeExchange(make_rows(BASE_MS, 3), page_size=1000)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 2 * HOUR_MS,
        max_retries=1,
        now_ms=now_ms,
    )

    count = conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
    max_ts = conn.execute("SELECT MAX(timestamp) FROM candles").fetchone()[0]
    assert count == 1
    assert max_ts == BASE_MS


def test_live_tail_refresh_updates_stale_cached_bar(conn: sqlite3.Connection) -> None:
    save_candles(conn, "fake", "BTC/USDT", "1h", make_rows(BASE_MS, 2, volume=1.0))

    now_ms = BASE_MS + 2 * HOUR_MS + 30 * 60 * 1000
    exchange = FakeExchange(make_rows(BASE_MS, 2, volume=999.0), page_size=1000)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 2 * HOUR_MS,
        max_retries=1,
        now_ms=now_ms,
    )

    df = load_candles(conn, "fake", "BTC/USDT", "1h", BASE_MS, BASE_MS + 2 * HOUR_MS)
    assert [float(value) for value in df["volume"]] == [1.0, 999.0]


def test_cached_historical_range_is_skipped(
    conn: sqlite3.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exchange = FakeExchange(make_rows(BASE_MS, 2), page_size=1000)
    args = (
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 2 * HOUR_MS,
    )

    fetch_and_cache(*args, max_retries=1, now_ms=BASE_MS + 100 * HOUR_MS)
    capsys.readouterr()

    fetch_and_cache(*args, max_retries=1, now_ms=BASE_MS + 100 * HOUR_MS)

    output = capsys.readouterr().out
    assert "Cache already covers" in output
    assert "last fetched:" in output
    assert exchange.calls == 1


def test_force_refresh_redownloads_historical_range(conn: sqlite3.Connection) -> None:
    save_candles(conn, "fake", "BTC/USDT", "1h", make_rows(BASE_MS, 2, volume=1.0))
    exchange = FakeExchange(make_rows(BASE_MS, 2, volume=999.0), page_size=1000)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 2 * HOUR_MS,
        max_retries=1,
        now_ms=BASE_MS + 100 * HOUR_MS,
        force_refresh=True,
    )

    df = load_candles(conn, "fake", "BTC/USDT", "1h", BASE_MS, BASE_MS + 2 * HOUR_MS)
    assert [float(value) for value in df["volume"]] == [999.0, 999.0]


def test_delete_unclosed_candles(conn: sqlite3.Connection) -> None:
    save_candles(conn, "fake", "BTC/USDT", "1h", make_rows(BASE_MS, 2))
    now_ms = BASE_MS + HOUR_MS + 30 * 60 * 1000

    removed = delete_unclosed_candles(conn, "fake", "BTC/USDT", "1h", HOUR_MS, now_ms)

    assert removed == 1
    count = conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
    assert count == 1


def test_fetch_retries_transient_errors_then_succeeds(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("crypto_backtester.download.time.sleep", lambda _: None)
    exchange = FakeExchange(make_rows(BASE_MS, 3), failures=2)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 3 * HOUR_MS,
        max_retries=3,
        now_ms=BASE_MS + 10 * HOUR_MS,
    )

    assert exchange.calls == 3
    assert conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 3


def test_fetch_raises_after_retries_are_exhausted(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("crypto_backtester.download.time.sleep", lambda _: None)
    exchange = FakeExchange(make_rows(BASE_MS, 3), failures=10)

    with pytest.raises(RuntimeError, match="after 2 attempts"):
        fetch_and_cache(
            exchange,
            HOUR_MS,
            conn,
            "BTC/USDT",
            "1h",
            BASE_MS,
            BASE_MS + 3 * HOUR_MS,
            max_retries=2,
            now_ms=BASE_MS + 10 * HOUR_MS,
        )

    assert exchange.calls == 2


def test_non_retryable_errors_fail_fast(conn: sqlite3.Connection) -> None:
    exchange = FakeExchange(make_rows(BASE_MS, 3), failures=10, failure_type=ValueError)

    with pytest.raises(RuntimeError, match="Non-retryable"):
        fetch_and_cache(
            exchange,
            HOUR_MS,
            conn,
            "BTC/USDT",
            "1h",
            BASE_MS,
            BASE_MS + 3 * HOUR_MS,
            max_retries=5,
            now_ms=BASE_MS + 10 * HOUR_MS,
        )

    assert exchange.calls == 1


def test_cache_is_scoped_per_exchange(conn: sqlite3.Connection) -> None:
    save_candles(conn, "binance", "BTC/USDT", "1h", make_rows(BASE_MS, 3, volume=1.0))
    exchange = FakeExchange(make_rows(BASE_MS, 3, volume=9.0), exchange_id="kraken")

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 3 * HOUR_MS,
        max_retries=1,
        now_ms=BASE_MS + 10 * HOUR_MS,
    )

    assert exchange.calls == 1
    binance = load_candles(conn, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + 3 * HOUR_MS)
    kraken = load_candles(conn, "kraken", "BTC/USDT", "1h", BASE_MS, BASE_MS + 3 * HOUR_MS)
    assert [float(value) for value in binance["volume"]] == [1.0, 1.0, 1.0]
    assert [float(value) for value in kraken["volume"]] == [9.0, 9.0, 9.0]
    assert get_last_fetch(conn, exchange="kraken", symbol="BTC/USDT") is not None


def test_pagination_stall_guard_terminates(conn: sqlite3.Connection) -> None:
    exchange = FakeExchange(make_rows(BASE_MS, 1), page_size=1)

    fetch_and_cache(
        exchange,
        HOUR_MS,
        conn,
        "BTC/USDT",
        "1h",
        BASE_MS,
        BASE_MS + 10 * HOUR_MS,
        max_retries=1,
        now_ms=BASE_MS + 10 * HOUR_MS,
    )

    assert exchange.calls == 1
    assert conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 1


def test_monthly_candles_do_not_report_false_gaps() -> None:
    monthly = [month_ms(2024, month) for month in range(1, 13)]
    step_ms = 30 * DAY_MS

    assert _missing_ranges(monthly, month_ms(2024, 1), month_ms(2025, 1), step_ms, "1M") == []

    index = pd.to_datetime(monthly, unit="ms", utc=True)
    df = pd.DataFrame(index=index)
    assert find_gaps(df, month_ms(2024, 1), month_ms(2025, 1), step_ms, timeframe="1M") == []


def test_monthly_missing_month_is_detected() -> None:
    monthly = [month_ms(2024, month) for month in range(1, 13) if month != 7]
    step_ms = 30 * DAY_MS

    gaps = _missing_ranges(monthly, month_ms(2024, 1), month_ms(2025, 1), step_ms, "1M")

    assert gaps == [(month_ms(2024, 7), month_ms(2024, 8))]


def test_empty_window_reports_no_gaps() -> None:
    assert _missing_ranges([], BASE_MS, BASE_MS, HOUR_MS) == []


def test_monthly_boundaries_handle_december_and_leap_february() -> None:
    assert get_prev_timestamp(month_ms(2024, 1), "1M", 30 * DAY_MS) == month_ms(2023, 12)
    assert get_next_timestamp(month_ms(2024, 12), "1M", 30 * DAY_MS) == month_ms(2025, 1)
    assert get_next_timestamp(month_ms(2024, 2), "1M", 30 * DAY_MS) == month_ms(2024, 3)


def test_monthly_last_closed_bar_is_previous_month() -> None:
    now = int(datetime(2024, 3, 15, 12, 0, tzinfo=UTC).timestamp() * 1000)
    assert get_last_closed_bar_close_ts("1M", 30 * DAY_MS, now) == month_ms(2024, 3)


def test_weekly_last_closed_bar_is_this_weeks_monday() -> None:
    now = int(datetime(2024, 1, 3, 12, 0, tzinfo=UTC).timestamp() * 1000)  # Wednesday
    assert get_last_closed_bar_close_ts("1w", 7 * DAY_MS, now) == month_ms(2024, 1)


def test_resolve_end_clamps_future_request_to_last_closed_bar() -> None:
    now = int(datetime(2024, 1, 1, 12, 30, tzinfo=UTC).timestamp() * 1000)
    requested = _date_to_ms("2024-01-02")

    effective, clamped = resolve_end_ms(requested, "1h", HOUR_MS, now)

    assert clamped is True
    assert effective == int(datetime(2024, 1, 1, 12, 0, tzinfo=UTC).timestamp() * 1000)


def test_resolve_end_keeps_past_and_boundary_requests() -> None:
    now = int(datetime(2024, 1, 1, 12, 30, tzinfo=UTC).timestamp() * 1000)
    boundary = int(datetime(2024, 1, 1, 12, 0, tzinfo=UTC).timestamp() * 1000)

    assert resolve_end_ms(boundary, "1h", HOUR_MS, now) == (boundary, False)
    assert resolve_end_ms(boundary - HOUR_MS, "1h", HOUR_MS, now) == (boundary - HOUR_MS, False)


def test_resolve_end_clamps_monthly_request() -> None:
    now = int(datetime(2024, 3, 15, tzinfo=UTC).timestamp() * 1000)
    requested = _date_to_ms("2024-04-01")

    effective, clamped = resolve_end_ms(requested, "1M", 30 * DAY_MS, now)

    assert clamped is True
    assert effective == month_ms(2024, 3)


def test_warmup_start_uses_calendar_months() -> None:
    start = int(datetime(2024, 1, 15, tzinfo=UTC).timestamp() * 1000)

    assert get_warmup_start(start, "1M", 30 * DAY_MS, 3) == month_ms(2023, 10)
    assert get_warmup_start(BASE_MS, "1h", HOUR_MS, 3) == BASE_MS - 3 * HOUR_MS


def test_is_candle_closed_respects_calendar_months() -> None:
    feb_start = month_ms(2024, 2)
    now = int(datetime(2024, 2, 15, tzinfo=UTC).timestamp() * 1000)

    assert is_candle_closed(feb_start, "1M", 30 * DAY_MS, now) is False
    assert is_candle_closed(month_ms(2024, 1), "1M", 30 * DAY_MS, now) is True
