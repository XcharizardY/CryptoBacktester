"""Strategy interface and built-in signal generators."""

import ast
import copy
import importlib
import numbers
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from crypto_backtester.constants import OHLCV_COLUMNS
from crypto_backtester.engine import add_moving_averages, generate_signals


class LookAheadError(SystemExit):
    """Raised when a strategy's signal depends on rows after the signal bar."""


class Strategy(ABC):
    """Vectorized strategy interface.

    Subclasses return a DataFrame with the input OHLCV columns plus a binary
    ``signal`` column. The engine executes a signal from bar N at bar N+1's
    open, so strategy code must only use information available at the signal
    bar's close. ``prepare_strategy`` also reruns ``prepare`` on shorter
    prefixes and rejects strategies whose overlapping signals change, so
    implementations must be causal and deterministic.
    """

    name: ClassVar[str] = "strategy"

    def __init__(self, **params: Any) -> None:
        self.params = dict(params)

    @classmethod
    def parameter_defaults(cls) -> dict[str, Any]:
        """Return default parameter values for this strategy."""
        return {}

    def warmup_bars(self) -> int:
        """Return how many bars of history the strategy needs before evaluation."""
        return 0

    @abstractmethod
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add indicators and a binary signal column to a copy of df."""

    def label(self) -> str:
        """Return a human-readable strategy label for reports."""
        if not self.params:
            return self.name
        rendered = ", ".join(f"{key}={value}" for key, value in sorted(self.params.items()))
        return f"{self.name}({rendered})"


class MovingAverageCrossover(Strategy):
    """Fast/slow simple moving-average crossover."""

    name = "MA crossover"

    def __init__(self, fast: int = 20, slow: int = 50, **extra: Any) -> None:
        if extra:
            unknown = ", ".join(sorted(extra))
            raise TypeError(f"Unknown MovingAverageCrossover parameter(s): {unknown}")
        for name, value in (("fast", fast), ("slow", slow)):
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or float(value) != int(value):
                raise ValueError(f"{name} must be an integer")
        fast = int(fast)
        slow = int(slow)
        if fast <= 0 or slow <= 0:
            raise ValueError("fast and slow must be positive")
        if fast >= slow:
            raise ValueError("fast must be smaller than slow")
        super().__init__(fast=fast, slow=slow)

    @property
    def fast(self) -> int:
        return int(self.params["fast"])

    @property
    def slow(self) -> int:
        return int(self.params["slow"])

    @classmethod
    def parameter_defaults(cls) -> dict[str, Any]:
        return {"fast": 20, "slow": 50}

    def warmup_bars(self) -> int:
        return self.slow

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = add_moving_averages(df, self.fast, self.slow)
        return generate_signals(prepared)

    def label(self) -> str:
        return f"MA({self.fast}/{self.slow}) crossover"


STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    "ma": MovingAverageCrossover,
    "moving-average": MovingAverageCrossover,
    "moving_average": MovingAverageCrossover,
    "crossover": MovingAverageCrossover,
}


def parse_scalar(value: str) -> Any:
    """Parse a CLI scalar into bool/int/float/string."""
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_strategy_params(values: list[str]) -> dict[str, Any]:
    """Parse repeated ``key=value`` strategy parameter arguments."""
    params: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"Strategy parameter must look like key=value: {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"Strategy parameter has an empty key: {item!r}")
        params[key] = parse_scalar(raw_value)
    return params


def get_strategy_class(spec: str) -> type[Strategy]:
    """Resolve a built-in strategy alias or ``module:Class`` path."""
    normalized = spec.strip()
    if normalized.lower() in STRATEGY_REGISTRY:
        return STRATEGY_REGISTRY[normalized.lower()]

    if ":" in normalized:
        module_name, class_name = normalized.split(":", 1)
    elif "." in normalized:
        module_name, class_name = normalized.rsplit(".", 1)
    else:
        raise SystemExit(
            f"Unknown strategy {spec!r}. Use one of {sorted(STRATEGY_REGISTRY)} or module:Class."
        )

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise SystemExit(f"Could not import strategy module {module_name!r}: {exc}") from exc

    try:
        strategy_class = getattr(module, class_name)
    except AttributeError as exc:
        raise SystemExit(f"Strategy class {class_name!r} not found in {module_name!r}.") from exc

    if not isinstance(strategy_class, type) or not issubclass(strategy_class, Strategy):
        raise SystemExit(f"Strategy {spec!r} must subclass crypto_backtester.strategy.Strategy.")
    return strategy_class


def create_strategy(spec: str, params: dict[str, Any]) -> Strategy:
    """Instantiate a strategy from a spec and parameter mapping."""
    strategy_class = get_strategy_class(spec)
    try:
        return strategy_class(**params)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid parameters for strategy {spec!r}: {exc}") from exc


def _validate_prepared(df: pd.DataFrame, prepared: Any) -> pd.DataFrame:
    """Validate one strategy output frame."""
    if not isinstance(prepared, pd.DataFrame):
        raise SystemExit("Strategy.prepare() must return a pandas DataFrame.")
    if "signal" not in prepared.columns:
        raise SystemExit("Strategy.prepare() must add a 'signal' column.")
    missing_ohlcv = [column for column in OHLCV_COLUMNS if column not in prepared.columns]
    if missing_ohlcv:
        raise SystemExit(
            "Strategy.prepare() must preserve the OHLCV columns; missing: "
            + ", ".join(missing_ohlcv)
            + "."
        )
    if len(prepared) != len(df) or not prepared.index.equals(df.index):
        raise SystemExit("Strategy.prepare() must preserve the input DataFrame index and row count.")

    changed_prices = [
        column
        for column in OHLCV_COLUMNS
        if not np.array_equal(
            prepared[column].to_numpy(),
            df[column].to_numpy(),
            equal_nan=True,
        )
    ]
    if changed_prices:
        raise SystemExit(
            "Strategy.prepare() must preserve the input OHLCV values; modified: "
            + ", ".join(changed_prices)
            + "."
        )

    signal = prepared["signal"]
    values = signal.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise SystemExit("Strategy signal contains NaN or infinite values.")
    if not np.isin(values, (0.0, 1.0)).all():
        raise SystemExit("Strategy signal must contain only 0 (flat) and 1 (long).")
    return prepared


def _prepare_once(df: pd.DataFrame, strategy: Strategy, *, phase: str = "") -> pd.DataFrame:
    """Run one prepare() call and validate the result."""
    try:
        prepared = strategy.prepare(df)
    except Exception as exc:
        suffix = f" {phase}" if phase else ""
        raise SystemExit(f"Strategy {strategy.label()} failed while preparing signals{suffix}: {exc}") from exc
    return _validate_prepared(df, prepared)


def _clone_for_audit(strategy: Strategy) -> Strategy:
    """Return a pristine strategy instance for a look-ahead probe."""
    try:
        return copy.deepcopy(strategy)
    except Exception as copy_error:
        try:
            return strategy.__class__(**strategy.params)
        except Exception as constructor_error:
            raise LookAheadError(
                f"Strategy {strategy.label()} could not be copied for the look-ahead audit: "
                f"{copy_error}; constructor fallback also failed: {constructor_error}"
            ) from constructor_error


def _audit_against_prefixes(df: pd.DataFrame, strategy: Strategy, prepared: pd.DataFrame) -> None:
    """Reject strategies whose signals change when future rows are removed."""
    row_count = len(df)
    cuts = sorted({row_count // 2, row_count - 1})
    full_signal = prepared["signal"].to_numpy(dtype=np.float64)

    for cut in cuts:
        if cut < 2 or cut >= row_count:
            continue
        probe = _clone_for_audit(strategy)

        prefix = df.iloc[:cut].copy()
        try:
            prefix_prepared = _prepare_once(prefix, probe, phase="during the look-ahead audit")
        except SystemExit as exc:
            raise LookAheadError(
                f"Strategy {strategy.label()} failed the look-ahead audit on a {cut}-bar prefix: {exc}"
            ) from exc

        prefix_signal = prefix_prepared["signal"].to_numpy(dtype=np.float64)
        mismatches = np.flatnonzero(prefix_signal != full_signal[:cut])
        if mismatches.size:
            index = int(mismatches[0])
            raise LookAheadError(
                f"Strategy {strategy.label()} appears to use future data (look-ahead): "
                f"signal at {df.index[index]} changes when the frame is truncated to {cut} rows "
                f"(truncated={prefix_signal[index]:.0f}, full={full_signal[index]:.0f})."
            )


def prepare_strategy(df: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    """Run a strategy, validate its signal column, and reject look-ahead.

    The look-ahead audit reruns ``prepare()`` on shorter prefixes of the same
    frame. A causal strategy must produce the same signal at every overlapping
    row; a mismatch means the signal depends on rows that would not have been
    available at that point in time.
    """
    # Copy before the main prepare() so a stateful strategy cannot carry
    # cached full-frame results into the audit probes.
    probe_source = _clone_for_audit(strategy)
    prepared = _prepare_once(df, strategy)
    _audit_against_prefixes(df, probe_source, prepared)
    return prepared
