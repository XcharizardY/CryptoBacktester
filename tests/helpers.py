"""Shared test helpers: deterministic candles and exchange doubles."""

from typing import Any

from crypto_backtester.constants import _date_to_ms

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
BASE_MS = _date_to_ms("2024-01-01")

DEFAULT_TIMEFRAMES = {
    "1m": 60,
    "15m": 900,
    "1h": 3600,
    "4h": 14_400,
    "1d": 86_400,
    "1w": 604_800,
    "1M": 2_592_000,
}


def make_rows(
    start_ms: int,
    count: int,
    step_ms: int = HOUR_MS,
    volume: float = 1.0,
) -> list[list[float]]:
    """Create deterministic OHLCV rows."""
    rows: list[list[float]] = []
    for i in range(count):
        price = 100.0 + i * 0.1
        rows.append(
            [
                float(start_ms + i * step_ms),
                price,
                price + 1.0,
                price - 1.0,
                price + 0.5,
                volume,
            ]
        )
    return rows


class FakeExchange:
    """Minimal ccxt exchange double used by downloader and CLI tests."""

    def __init__(
        self,
        candles: list[list[float]],
        page_size: int = 1000,
        failures: int = 0,
        failure_type: type[Exception] = ConnectionError,
        exchange_id: str = "fake",
        markets: dict[str, Any] | None = None,
        timeframes: dict[str, int] | None = None,
    ) -> None:
        self.candles = candles
        self.page_size = page_size
        self.failures = failures
        self.failure_type = failure_type
        self.id = exchange_id
        self.markets = markets if markets is not None else {"BTC/USDT": {}, "ETH/USDT": {}, "SOL/USDT": {}}
        self.timeframes = timeframes if timeframes is not None else dict(DEFAULT_TIMEFRAMES)
        self.calls = 0

    def load_markets(self) -> dict[str, Any]:
        return self.markets

    def parse_timeframe(self, timeframe: str) -> int:
        if timeframe not in self.timeframes:
            raise ValueError(f"unsupported timeframe: {timeframe}")
        return self.timeframes[timeframe]

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise self.failure_type("temporary exchange failure")
        lower = int(since) if since is not None else 0
        return [row[:] for row in self.candles if row[0] >= lower][: self.page_size]

    def close(self) -> None:
        return None


class CliFakeExchange(FakeExchange):
    """Backward-compatible name for the CLI exchange double."""
