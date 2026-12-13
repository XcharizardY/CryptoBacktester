"""Grid-search optimization for strategy parameters."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from crypto_backtester.backtest import run_strategy_window
from crypto_backtester.strategy import (
    LookAheadError,
    Strategy,
    create_strategy,
    parse_scalar,
    prepare_strategy,
)

OBJECTIVES = (
    "sqn",
    "calmar_ratio",
    "sharpe_ratio",
    "sortino_ratio",
    "cagr_pct",
    "total_return_pct",
    "profit_factor",
    "expectancy_pct",
)


@dataclass
class OptimizationTrial:
    """One parameter combination and its training objective."""

    params: dict[str, Any]
    score: float
    symbol_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Best parameters and all evaluated trials, sorted best-first."""

    best_params: dict[str, Any]
    objective: str
    trials: list[OptimizationTrial]
    evaluated: int = 0
    passed: int = 0


def _numeric_range(start: float, stop: float, step: float) -> list[int | float]:
    if step <= 0:
        raise SystemExit("Optimization range step must be greater than zero.")
    if stop < start:
        raise SystemExit("Optimization range stop must be greater than or equal to start.")
    count = int(np.floor((stop - start) / step + 1e-12)) + 1
    values = [start + index * step for index in range(count)]
    if all(float(value).is_integer() for value in values):
        return [int(round(value)) for value in values]
    return [round(float(value), 12) for value in values]


def _parse_grid_values(raw: str) -> list[Any]:
    text = raw.strip()
    if not text:
        raise SystemExit("Optimization parameter list cannot be empty.")
    if "," in text:
        return [parse_scalar(part) for part in text.split(",") if part.strip()]
    if ":" in text:
        parts = [part.strip() for part in text.split(":")]
        if len(parts) not in (2, 3):
            raise SystemExit(f"Optimization range must be start:stop[:step], got {raw!r}.")
        try:
            start = float(parts[0])
            stop = float(parts[1])
            step = float(parts[2]) if len(parts) == 3 else 1.0
        except ValueError as exc:
            raise SystemExit(f"Optimization ranges must be numeric, got {raw!r}.") from exc
        return _numeric_range(start, stop, step)
    return [parse_scalar(text)]


def parse_optimization_grid(values: list[str]) -> dict[str, list[Any]]:
    """Parse repeated ``name=grid`` optimization arguments."""
    grid: dict[str, list[Any]] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"Optimization parameter must look like name=range: {item!r}")
        name, raw_values = item.split("=", 1)
        name = name.strip()
        if not name:
            raise SystemExit(f"Optimization parameter has an empty name: {item!r}")
        if name in grid:
            raise SystemExit(f"Optimization parameter {name!r} was supplied more than once.")
        grid[name] = _parse_grid_values(raw_values)
    if not grid:
        raise SystemExit("At least one --optimize parameter range is required.")
    return grid


def _metric_score(metrics: dict[str, Any], objective: str) -> float:
    value = metrics.get(objective)
    if value is None:
        return float("-inf")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("-inf")
    return number if np.isfinite(number) else float("-inf")


def _prepare(strategy: Strategy, df: pd.DataFrame) -> pd.DataFrame:
    return prepare_strategy(df, strategy)


def optimize_strategy(
    frames: Mapping[str, pd.DataFrame],
    strategy_spec: str,
    base_params: dict[str, Any],
    grid: dict[str, list[Any]],
    train_start_ms: int,
    train_end_ms: int,
    starting_cash: float,
    fee_rate: float,
    slippage_rate: float,
    allocation: float,
    objective: str,
    min_trades: int = 0,
    top_n: int = 10,
    gap_flags: Mapping[str, bool] | None = None,
    has_gaps: bool = False,
) -> OptimizationResult:
    """Evaluate every parameter combination on the training window.

    With multiple symbols the ranking score is the median of each symbol's
    objective, and a combination must satisfy ``min_trades`` on every symbol.
    All training windows start flat; pre-window candles are used only for
    indicator warmup. Frames are truncated before ``train_end_ms`` prior to
    calling ``prepare()``, so held-out data never reaches the strategy.
    """
    if objective not in OBJECTIVES:
        raise SystemExit(f"Unknown objective {objective!r}. Choose from {', '.join(OBJECTIVES)}.")
    if not frames:
        raise SystemExit("No symbols were supplied for optimization.")
    if train_end_ms <= train_start_ms:
        raise SystemExit("Optimization requires a training window with at least two bars.")

    names = list(grid)
    combinations = list(product(*(grid[name] for name in names)))
    trials: list[OptimizationTrial] = []
    passed = 0
    train_end_dt = pd.Timestamp(train_end_ms, unit="ms", tz="UTC")
    train_frames = {
        symbol: frame.loc[frame.index < train_end_dt].copy() for symbol, frame in frames.items()
    }

    for combination in combinations:
        params = dict(base_params)
        params.update(dict(zip(names, combination, strict=True)))

        symbol_scores: dict[str, float] = {}
        valid = True
        for symbol, frame in train_frames.items():
            try:
                # A fresh instance per symbol keeps stateful strategies isolated.
                strategy = create_strategy(strategy_spec, dict(params))
                prepared = _prepare(strategy, frame)
                result = run_strategy_window(
                    prepared,
                    train_start_ms,
                    train_end_ms,
                    starting_cash,
                    fee_rate,
                    slippage_rate,
                    allocation,
                    has_gaps=(gap_flags or {}).get(symbol, has_gaps),
                    carry_warmup_signal=False,
                )
            except LookAheadError:
                raise
            except SystemExit:
                valid = False
                break
            if int(result.metrics["num_trades"]) < min_trades:
                valid = False
                break
            score = _metric_score(result.metrics, objective)
            if not np.isfinite(score):
                valid = False
                break
            symbol_scores[symbol] = score

        if valid:
            passed += 1
            trials.append(
                OptimizationTrial(
                    params=params,
                    score=float(np.median(list(symbol_scores.values()))),
                    symbol_scores=symbol_scores,
                )
            )

    if not trials:
        raise SystemExit(
            "No parameter combination produced a finite objective "
            f"with at least {min_trades} trade(s) per symbol."
        )

    trials.sort(key=lambda trial: trial.score, reverse=True)
    return OptimizationResult(
        best_params=trials[0].params,
        objective=objective,
        trials=trials[:top_n],
        evaluated=len(combinations),
        passed=passed,
    )


# Concise public alias for callers that expect an ``optimize()`` entry point.
optimize = optimize_strategy
