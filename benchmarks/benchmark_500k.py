"""Synthetic speed benchmark for this engine and optional reference libraries.

Run from the repository root:

    python benchmarks/benchmark_500k.py
    python benchmarks/benchmark_500k.py --bars 100000 --engines ours,vectorbt

Reference engines are only loaded when installed and selected. Their fills are
aligned to the next bar open where the library allows it, but this is a speed
comparison, not an accounting parity test.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Make ``python benchmarks/benchmark_500k.py`` work from a checkout without an
# editable install. Python otherwise puts only ``benchmarks/`` on sys.path.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from crypto_backtester.engine import run_backtest  # noqa: E402
from crypto_backtester.strategy import MovingAverageCrossover, prepare_strategy  # noqa: E402


@dataclass
class BenchResult:
    name: str
    elapsed: float | None
    trades: int | None = None
    error: str | None = None


def make_data(count: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, count)))
    opens = np.empty(count)
    opens[0] = close[0]
    opens[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.00005, count - 1))
    high = np.maximum(opens, close) * (1.0 + rng.uniform(0.0, 0.001, count))
    low = np.minimum(opens, close) * (1.0 - rng.uniform(0.0, 0.001, count))
    volume = rng.uniform(1.0, 100.0, count)
    index = pd.date_range("2020-01-01", periods=count, freq="h", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


def run_ours(df: pd.DataFrame, fast: int, slow: int, fee: float, slippage: float) -> BenchResult:
    started = time.perf_counter()
    prepared = prepare_strategy(df, MovingAverageCrossover(fast=fast, slow=slow))
    _, trades = run_backtest(
        prepared,
        starting_cash=10_000.0,
        fee_rate=fee,
        slippage_rate=slippage,
        allocation=1.0,
        initial_signal=False,
    )
    return BenchResult("crypto_backtester", time.perf_counter() - started, len(trades))


def run_backtesting(
    df: pd.DataFrame,
    signals: pd.Series,
    fee: float,
) -> BenchResult:
    try:
        import backtesting.backtesting as bt_internal
        from backtesting import Backtest
        from backtesting import Strategy as BacktestingStrategy
    except ImportError as exc:
        return BenchResult("backtesting.py", None, error=str(exc))

    class SignalStrategy(BacktestingStrategy):
        signal_series = signals

        def init(self) -> None:
            pass

        def next(self) -> None:
            desired = bool(self.signal_series.loc[self.data.index[-1]])
            if desired and not self.position:
                self.buy()
            elif not desired and self.position:
                self.position.close()

    bt_internal._tqdm = lambda iterable, **_kwargs: iterable
    started = time.perf_counter()
    stats = Backtest(
        df.rename(columns=str.title),
        SignalStrategy,
        cash=10_000.0,
        commission=fee,
        exclusive_orders=True,
        finalize_trades=True,
    ).run()
    return BenchResult("backtesting.py", time.perf_counter() - started, int(stats["# Trades"]))


def run_vectorbt(
    df: pd.DataFrame,
    signals: pd.Series,
    fee: float,
    slippage: float,
) -> BenchResult:
    try:
        import vectorbt as vbt
    except ImportError as exc:
        return BenchResult("vectorbt", None, error=str(exc))

    entries = (signals == 1) & (signals.shift(1) != 1)
    exits = (signals == 0) & (signals.shift(1) == 1)
    next_open = df["open"].shift(-1)

    def build(close: pd.Series, entry: pd.Series, exit_: pd.Series, price: pd.Series) -> Any:
        return vbt.Portfolio.from_signals(
            close=close,
            entries=entry,
            exits=exit_,
            price=price,
            init_cash=10_000.0,
            fees=fee,
            slippage=slippage,
            freq="1h",
            direction="longonly",
        )

    # Exclude numba's one-time JIT compilation from the measured run.
    warmup_end = min(200, len(df))
    build(
        df["close"].iloc[:warmup_end],
        entries.iloc[:warmup_end],
        exits.iloc[:warmup_end],
        next_open.iloc[:warmup_end],
    )

    started = time.perf_counter()
    try:
        portfolio = build(df["close"], entries, exits, next_open)
        elapsed = time.perf_counter() - started
        return BenchResult("vectorbt", elapsed, int(portfolio.trades.count()))
    except Exception as exc:  # optional dependency and API drift
        return BenchResult("vectorbt", None, error=f"{type(exc).__name__}: {exc}")


def run_backtrader(
    df: pd.DataFrame,
    signals: pd.Series,
    fee: float,
    slippage: float,
) -> BenchResult:
    try:
        import backtrader as bt
    except ImportError as exc:
        return BenchResult("backtrader", None, error=str(exc))

    class SignalStrategy(bt.Strategy):
        params = (("signals", None),)

        def __init__(self) -> None:
            self.trade_count = 0

        def notify_trade(self, trade: Any) -> None:
            if trade.isclosed:
                self.trade_count += 1

        def next(self) -> None:
            index = len(self) - 1
            desired = bool(self.p.signals[index])
            if desired and not self.position:
                self.buy()
            elif not desired and self.position:
                self.close()

    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(SignalStrategy, signals=signals.to_numpy())
    cerebro.broker.setcash(10_000.0)
    cerebro.broker.setcommission(commission=fee)
    cerebro.broker.set_slippage_perc(slippage * 100.0)
    started = time.perf_counter()
    strategies = cerebro.run()
    elapsed = time.perf_counter() - started
    return BenchResult("backtrader", elapsed, strategies[0].trade_count)


ENGINES: dict[str, Callable[..., BenchResult]] = {
    "ours": lambda df, signals, fee, slippage: run_ours(df, 20, 50, fee, slippage),
    "backtesting": lambda df, signals, fee, slippage: run_backtesting(df, signals, fee),
    "vectorbt": run_vectorbt,
    "backtrader": run_backtrader,
}


def _format_elapsed(result: BenchResult) -> str:
    if result.elapsed is None:
        return "skipped"
    return f"{result.elapsed:.3f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", type=int, default=500_000, help="Number of synthetic 1h bars")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic data seed")
    parser.add_argument("--fast", type=int, default=20, help="Fast MA window")
    parser.add_argument("--slow", type=int, default=50, help="Slow MA window")
    parser.add_argument("--fee", type=float, default=0.001, help="Fee per fill")
    parser.add_argument("--slippage", type=float, default=0.0005, help="Slippage per fill")
    parser.add_argument(
        "--engines",
        default="ours,backtesting,vectorbt,backtrader",
        help="Comma-separated engines: ours,backtesting,vectorbt,backtrader",
    )
    args = parser.parse_args()
    if args.bars <= 0:
        raise SystemExit("--bars must be greater than zero")

    selected = [name.strip().lower() for name in args.engines.split(",") if name.strip()]
    unknown = [name for name in selected if name not in ENGINES]
    if unknown:
        raise SystemExit(f"Unknown engine(s): {', '.join(unknown)}")

    print(f"Generating {args.bars:,} synthetic 1h bars (seed {args.seed})...")
    df = make_data(args.bars, args.seed)
    prepared = prepare_strategy(df, MovingAverageCrossover(fast=args.fast, slow=args.slow))
    signals = prepared["signal"].copy()

    results: list[BenchResult] = []
    for name in selected:
        print(f"Running {name}...", flush=True)
        try:
            if name == "ours":
                result = run_ours(df, args.fast, args.slow, args.fee, args.slippage)
            else:
                result = ENGINES[name](df, signals, args.fee, args.slippage)
        except Exception as exc:  # optional engine/API failure should not abort the benchmark
            result = BenchResult(name, None, error=f"{type(exc).__name__}: {exc}")
        results.append(result)
        if result.error:
            print(f"  skipped: {result.error}")
        else:
            print(f"  {_format_elapsed(result)} ({result.trades:,} trades)")

    baseline = next((result.elapsed for result in results if result.name == "crypto_backtester"), None)
    print("\n" + "=" * 78)
    print(f"  {'Engine':<22} {'Time':>10} {'Bars/sec':>14} {'Speed vs ours':>14} {'Trades':>9}")
    print("=" * 78)
    for result in results:
        if result.elapsed is None:
            print(f"  {result.name:<22} {'skipped':>10}")
            continue
        bars_per_second = args.bars / result.elapsed if result.elapsed > 0 else float("inf")
        relative = (
            f"{baseline / result.elapsed:.2f}x" if baseline is not None and result.elapsed > 0 else "n/a"
        )
        trades = "" if result.trades is None else f"{result.trades:,}"
        print(
            f"  {result.name:<22} {result.elapsed:>9.3f}s "
            f"{bars_per_second:>14,.0f} {relative:>10} {trades:>9}"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
