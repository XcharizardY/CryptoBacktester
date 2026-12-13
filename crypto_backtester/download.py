"""Exchange data downloading, gap detection, and cache management."""

import sqlite3
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import ccxt
import pandas as pd

from crypto_backtester.constants import FETCH_LIMIT, _fmt_ts
from crypto_backtester.db import (
    _cached_timestamps,
    delete_candles_from,
    get_last_fetch,
    log_fetch,
    save_candles,
)
from crypto_backtester.exchange import ExchangeProtocol


def _is_retryable_error(exc: BaseException) -> bool:
    """Return True only for errors that can plausibly succeed on retry.

    ccxt's hierarchy is used when available, but the downloader also accepts
    plain ``ConnectionError``/``TimeoutError`` so custom exchange adapters and
    tests do not need to import ccxt error types.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True

    retryable_names = (
        "NetworkError",
        "RequestTimeout",
        "ExchangeNotAvailable",
        "DDoSProtection",
        "RateLimitExceeded",
        "OnMaintenance",
    )
    for name in retryable_names:
        error_type = getattr(ccxt, name, None)
        if isinstance(error_type, type) and isinstance(exc, error_type):
            return True
    return False


def get_candle_close_ts(start_ts: int, timeframe: str, step_ms: int) -> int:
    """Return the closing timestamp for a candle that starts at start_ts."""
    if timeframe == "1M":
        dt = datetime.fromtimestamp(start_ts / 1000, tz=UTC)
        year = dt.year + 1 if dt.month == 12 else dt.year
        month = 1 if dt.month == 12 else dt.month + 1
        next_dt = datetime(year, month, 1, 0, 0, 0, tzinfo=UTC)
        return int(next_dt.timestamp() * 1000)
    return start_ts + step_ms


def get_next_timestamp(start_ts: int, timeframe: str, step_ms: int) -> int:
    """Return the expected opening timestamp for the candle immediately following start_ts."""
    return get_candle_close_ts(start_ts, timeframe, step_ms)


def get_prev_timestamp(start_ts: int, timeframe: str, step_ms: int) -> int:
    """Return the expected opening timestamp for the candle immediately preceding start_ts."""
    if timeframe == "1M":
        dt = datetime.fromtimestamp(start_ts / 1000, tz=UTC)
        year = dt.year - 1 if dt.month == 1 else dt.year
        month = 12 if dt.month == 1 else dt.month - 1
        prev_dt = datetime(year, month, 1, 0, 0, 0, tzinfo=UTC)
        return int(prev_dt.timestamp() * 1000)
    return start_ts - step_ms


def is_candle_closed(
    start_ts: int,
    timeframe: str,
    step_ms: int,
    now_ms: int | None = None,
) -> bool:
    """Check if the candle that opened at start_ts has finished and closed by now_ms."""
    if now_ms is None:
        now_ms = int(datetime.now(UTC).timestamp() * 1000)
    close_ts = get_candle_close_ts(start_ts, timeframe, step_ms)
    return close_ts <= now_ms


def get_last_closed_bar_close_ts(
    timeframe: str,
    step_ms: int,
    now_ms: int | None = None,
) -> int:
    """Return the exclusive end timestamp of the last fully closed bar.

    For fixed intervals this is the start of the currently forming bar. Calendar
    timeframes need special handling: monthly bars close at the start of the
    next month, and weekly bars (as returned by major crypto exchanges) open on
    Monday at 00:00 UTC.
    """
    if now_ms is None:
        now_ms = int(datetime.now(UTC).timestamp() * 1000)

    if timeframe == "1M":
        dt = datetime.fromtimestamp(now_ms / 1000, tz=UTC)
        current_month_start = datetime(dt.year, dt.month, 1, 0, 0, 0, tzinfo=UTC)
        return int(current_month_start.timestamp() * 1000)

    if timeframe == "1w":
        dt = datetime.fromtimestamp(now_ms / 1000, tz=UTC)
        current_week_start = (dt - timedelta(days=dt.weekday())).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return int(current_week_start.timestamp() * 1000)

    # Standard fixed-interval candle bars aligned with the UTC epoch.
    return now_ms - (now_ms % step_ms)


def resolve_end_ms(
    requested_end_ms: int,
    timeframe: str,
    step_ms: int,
    now_ms: int | None = None,
) -> tuple[int, bool]:
    """Clamp a requested exclusive end to the last closed bar.

    Returns the effective end timestamp and whether clamping occurred. Requesting
    data through the future must not make the downloader treat the still-forming
    bar as missing historical data.
    """
    last_closed = get_last_closed_bar_close_ts(timeframe, step_ms, now_ms)
    if requested_end_ms > last_closed:
        return last_closed, True
    return requested_end_ms, False


def get_warmup_start(start_ms: int, timeframe: str, step_ms: int, bars: int) -> int:
    """Return the opening timestamp `bars` candles before start_ms."""
    if bars < 0:
        raise ValueError("bars must be non-negative")
    current = start_ms
    for _ in range(bars):
        current = get_prev_timestamp(current, timeframe, step_ms)
    return current


def delete_unclosed_candles(
    conn: sqlite3.Connection,
    exchange: str,
    symbol: str,
    timeframe: str,
    step_ms: int,
    now_ms: int | None = None,
) -> int:
    """Delete cached candles that have not closed yet."""
    first_open_bar = get_last_closed_bar_close_ts(timeframe, step_ms, now_ms)
    return delete_candles_from(conn, exchange, symbol, timeframe, first_open_bar)


def _missing_ranges(
    existing_ts: Sequence[int],
    start_ms: int,
    end_ms: int,
    step_ms: int,
    timeframe: str = "",
) -> list[tuple[int, int]]:
    """Identify missing ranges in existing timestamps against expected grid intervals."""
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")
    if end_ms <= start_ms:
        return []

    if not existing_ts:
        return [(start_ms, end_ms)]

    gaps: list[tuple[int, int]] = []

    if timeframe == "1M":
        # Calendar months have variable lengths, so step through month starts.
        aligned_start = existing_ts[0]
        while True:
            prev = get_prev_timestamp(aligned_start, timeframe, step_ms)
            if prev < start_ms:
                break
            aligned_start = prev

        last_expected_next = get_next_timestamp(existing_ts[-1], timeframe, step_ms)
        if last_expected_next < end_ms:
            aligned_end = last_expected_next
            while True:
                nxt = get_next_timestamp(aligned_end, timeframe, step_ms)
                if nxt >= end_ms:
                    break
                aligned_end = nxt
            last_expected_next_end = min(get_next_timestamp(aligned_end, timeframe, step_ms), end_ms)
        else:
            last_expected_next_end = end_ms
    else:
        # Fixed intervals can be aligned arithmetically, avoiding a per-bar loop
        # when the cache starts far from the requested range.
        aligned_start = existing_ts[0] - ((existing_ts[0] - start_ms) // step_ms) * step_ms
        last_expected_next = get_next_timestamp(existing_ts[-1], timeframe, step_ms)
        if last_expected_next < end_ms:
            aligned_end = existing_ts[-1] + ((end_ms - 1 - existing_ts[-1]) // step_ms) * step_ms
            last_expected_next_end = min(aligned_end + step_ms, end_ms)
        else:
            last_expected_next_end = end_ms

    if existing_ts[0] > aligned_start:
        gaps.append((aligned_start, existing_ts[0]))

    # Internal gaps.
    for current, following in zip(existing_ts, existing_ts[1:]):
        expected_next = get_next_timestamp(current, timeframe, step_ms)
        if following > expected_next:
            gaps.append((expected_next, following))

    # Tail gap, if any expected candle is missing before end_ms.
    if last_expected_next < end_ms:
        gaps.append((last_expected_next, last_expected_next_end))

    return gaps


def find_gaps(
    df: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    step_ms: int,
    timeframe: str = "",
) -> list[tuple[int, int]]:
    """Find missing candle intervals in a DataFrame indexed by DatetimeIndex."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex")

    index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    existing_ts = ((index - epoch) // pd.Timedelta(milliseconds=1)).astype("int64").tolist()
    existing_ts = [ts for ts in existing_ts if start_ms <= ts < end_ms]
    return _missing_ranges(existing_ts, start_ms, end_ms, step_ms, timeframe=timeframe)


def fetch_and_cache(
    exchange: ExchangeProtocol,
    step_ms: int,
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
    max_retries: int = 3,
    now_ms: int | None = None,
    force_refresh: bool = False,
) -> None:
    """Fetch missing historical candles from an exchange and cache them in SQLite.

    Only fully closed candles are written. The final cached candle is refreshed
    when the requested range reaches the live edge, which repairs provisional
    rows written by older versions. ``force_refresh`` re-downloads the whole
    requested range instead of relying on the cache.
    """
    if now_ms is None:
        now_ms = int(datetime.now(UTC).timestamp() * 1000)
    exchange_id = exchange.id

    removed = delete_unclosed_candles(conn, exchange_id, symbol, timeframe, step_ms, now_ms)
    if removed:
        print(f"Removed {removed} unfinished candle(s) from the cache.")

    existing_ts = _cached_timestamps(conn, exchange_id, symbol, timeframe, start_ms, end_ms)

    if force_refresh:
        gaps = [(start_ms, end_ms)] if start_ms < end_ms else []
    else:
        gaps = _missing_ranges(existing_ts, start_ms, end_ms, step_ms, timeframe=timeframe)

        # A bar can be cached by an older version while still forming, then be
        # skipped forever because the cache considers it present. Re-fetch the
        # most recent cached bar whenever the request reaches the live edge.
        last_closed = get_last_closed_bar_close_ts(timeframe, step_ms, now_ms)
        if existing_ts and end_ms >= last_closed:
            last_ts = existing_ts[-1]
            refresh_end = min(get_next_timestamp(last_ts, timeframe, step_ms), end_ms)
            if last_ts < refresh_end:
                gaps.insert(0, (last_ts, refresh_end))

    if not gaps:
        last_fetch = get_last_fetch(conn, exchange_id, symbol, timeframe)
        last_str = f" (last fetched: {last_fetch['fetched_at']})" if last_fetch else ""
        print(f"Cache already covers {symbol} {timeframe} for the requested range{last_str} - skipping download.")
        return

    total_saved = 0
    for gap_start, gap_end in gaps:
        print(f"Fetching {symbol} {timeframe} from {exchange.id} ({_fmt_ts(gap_start)} -> {_fmt_ts(gap_end)})...")
        total_saved += _download_range(
            exchange,
            conn,
            symbol,
            timeframe,
            gap_start,
            gap_end,
            step_ms,
            max_retries,
            now_ms,
        )

    log_fetch(conn, exchange_id, symbol, timeframe, start_ms, end_ms)
    print(f"Done. {total_saved} candle row(s) written.")


def _download_range(
    exchange: ExchangeProtocol,
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    range_start: int,
    range_end: int,
    step_ms: int,
    max_retries: int,
    now_ms: int,
) -> int:
    """Download OHLCV candles for a range in batches, stopping on empty page or range end."""
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")
    if max_retries <= 0:
        raise ValueError("max_retries must be positive")

    cursor = range_start
    saved = 0

    while cursor < range_end:
        batch: list[list[float]] | None = None
        for attempt in range(1, max_retries + 1):
            try:
                batch = exchange.fetch_ohlcv(
                    symbol,
                    timeframe=timeframe,
                    since=cursor,
                    limit=FETCH_LIMIT,
                )
                break
            except Exception as exc:
                if not _is_retryable_error(exc):
                    raise RuntimeError(
                        f"Non-retryable error fetching {symbol} {timeframe} from {exchange.id}: {exc}"
                    ) from exc
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Failed to fetch {symbol} {timeframe} after {max_retries} attempts: {exc}"
                    ) from exc
                wait = 2 ** (attempt - 1)
                print(f"  fetch failed ({exc}); retrying in {wait}s...")
                time.sleep(wait)

        if not batch:
            break

        batch = sorted(batch, key=lambda row: row[0])
        raw_last_ts = int(batch[-1][0])

        # Keep only candles inside the range whose bars have fully closed.
        filtered = [
            row
            for row in batch
            if range_start <= row[0] < range_end and is_candle_closed(int(row[0]), timeframe, step_ms, now_ms)
        ]
        if filtered:
            saved += save_candles(conn, exchange.id, symbol, timeframe, filtered)

        # Guard against exchange pagination stalls.
        if raw_last_ts <= cursor:
            break

        cursor = get_next_timestamp(raw_last_ts, timeframe, step_ms)
        if cursor >= range_end:
            break

    return saved
