"""Exchange interface used by the downloader and CLI.

ccxt does not ship type stubs, so the codebase depends on this small protocol
instead of treating every exchange as ``Any``.
"""

from typing import Any, Protocol


class ExchangeProtocol(Protocol):
    """The subset of the ccxt exchange API used by this project."""

    id: str
    markets: dict[str, Any]
    timeframes: dict[str, int] | None

    def load_markets(self) -> Any:
        """Load and return the exchange markets."""
        ...

    def parse_timeframe(self, timeframe: str) -> float:
        """Return the number of seconds in a timeframe."""
        ...

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        """Return OHLCV rows for a symbol and timeframe."""
        ...

    def close(self) -> Any:
        """Release exchange resources."""
        ...
