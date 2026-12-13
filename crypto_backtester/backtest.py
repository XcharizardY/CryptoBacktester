"""Backtest orchestration shared by the CLI and optimizer."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from crypto_backtester.engine import Trade, compute_metrics, run_backtest


@dataclass
class BacktestResult:
    """Result of running one strategy over one date window."""

    df: pd.DataFrame
    trades: list[Trade]
    metrics: dict[str, Any]
    initial_signal: bool


def run_strategy_window(
    prepared: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    starting_cash: float,
    fee_rate: float,
    slippage_rate: float,
    allocation: float,
    has_gaps: bool = False,
    carry_warmup_signal: bool = True,
) -> BacktestResult:
    """Run a prepared strategy over [start_ms, end_ms).

    Signals before start_ms are used only for indicator warmup and, optionally,
    to carry an already-open position into the window. Set
    ``carry_warmup_signal=False`` for a clean out-of-sample test segment.
    """
    start_dt = pd.Timestamp(start_ms, unit="ms", tz="UTC")
    end_dt = pd.Timestamp(end_ms, unit="ms", tz="UTC")

    warmup_mask = prepared.index < start_dt
    if carry_warmup_signal and bool(warmup_mask.any()):
        initial_signal = bool(prepared.loc[warmup_mask, "signal"].iloc[-1])
    else:
        initial_signal = False

    eval_df = prepared.loc[(prepared.index >= start_dt) & (prepared.index < end_dt)].copy()
    if len(eval_df) < 2:
        raise SystemExit("Not enough evaluation candles remain to run the backtest.")

    avg_bar_seconds = float(eval_df.index.to_series().diff().dt.total_seconds().median())
    df_out, trades = run_backtest(
        eval_df,
        starting_cash=starting_cash,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        allocation=allocation,
        initial_signal=initial_signal,
    )
    metrics = compute_metrics(
        df_out,
        trades,
        starting_cash,
        avg_bar_seconds,
        has_gaps=has_gaps,
        initial_signal=initial_signal,
    )
    return BacktestResult(df=df_out, trades=trades, metrics=metrics, initial_signal=initial_signal)
