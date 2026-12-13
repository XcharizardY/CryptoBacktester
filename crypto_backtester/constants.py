"""Paths, constants, and formatting helpers."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

# Keep runtime data in the invocation directory rather than inside site-packages
# when the package is installed normally.
DEFAULT_DB_PATH = Path.cwd() / "data" / "market_data.db"

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
FETCH_LIMIT = 1000
SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60
SECONDS_PER_DAY = 24 * 60 * 60
INVALID_FILENAME_CHARS = '<>:"/\\|?*'


def _fmt_ts(ms: int) -> str:
    """Format millisecond timestamp to UTC YYYY-MM-DD HH:MM string."""
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M")


def _date_to_ms(value: str) -> int:
    """Parse YYYY-MM-DD UTC date string to millisecond timestamp."""
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)


def _safe_filename(value: str) -> str:
    """Replace characters that are invalid in Windows/POSIX file names."""
    return "".join("-" if char in INVALID_FILENAME_CHARS or ord(char) < 32 else char for char in value)


def _run_base_name(
    args: argparse.Namespace,
    run_stamp: str,
    symbol: str | None = None,
    strategy_label: str | None = None,
) -> str:
    """Create a safe base filename for saving run artifacts."""
    symbol_value = _safe_filename(str(symbol or getattr(args, "symbol", "run")))
    timeframe = _safe_filename(str(getattr(args, "timeframe", "tf")))
    label = strategy_label or getattr(args, "strategy_label", None)
    if label:
        strategy_slug = _safe_filename(str(label)).replace(" ", "_")
    else:
        fast = getattr(args, "fast", None)
        slow = getattr(args, "slow", None)
        strategy_slug = f"ma{fast if fast is not None else 'x'}-{slow if slow is not None else 'x'}"
    return f"{symbol_value}_{timeframe}_{strategy_slug}_{run_stamp}"
