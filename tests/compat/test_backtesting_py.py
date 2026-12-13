"""Parity checks against backtesting.py 0.6.6.

These tests are intentionally narrow: they verify execution timing, fill
prices, and per-trade returns for the same precomputed signal series. The last
trade is excluded from exit-price/return comparisons because backtesting.py's
``finalize_trades`` closes the final position at the last bar's open, while
this engine closes at the last bar's close. See README "Compatibility".
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("backtesting")
backtesting = pytest.importorskip("backtesting.backtesting")

from backtesting import Backtest  # noqa: E402
from backtesting import Strategy as BacktestingStrategy  # noqa: E402

from crypto_backtester.engine import run_backtest  # noqa: E402
from crypto_backtester.strategy import MovingAverageCrossover, prepare_strategy  # noqa: E402


def _make_ohlcv(count: int = 700, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.009, count)))
    opens = np.empty(count)
    opens[0] = close[0]
    opens[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.0004, count - 1))
    high = np.maximum(opens, close) * (1.0 + rng.uniform(0.0, 0.004, count))
    low = np.minimum(opens, close) * (1.0 - rng.uniform(0.0, 0.004, count))
    volume = rng.uniform(1.0, 10.0, count)
    index = pd.date_range("2024-01-01", periods=count, freq="h", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


def test_ma_trade_timing_and_returns_match_backtesting_py(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_ohlcv()
    prepared = prepare_strategy(df, MovingAverageCrossover(fast=10, slow=30))
    signals = prepared["signal"].copy()

    _, ours = run_backtest(
        prepared,
        starting_cash=10_000.0,
        fee_rate=0.001,
        slippage_rate=0.0,
        allocation=1.0,
        initial_signal=False,
    )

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

    # The progress bar would otherwise dominate the test output.
    monkeypatch.setattr(backtesting, "_tqdm", lambda iterable, **_kwargs: iterable)

    stats = Backtest(
        df.rename(columns=str.title),
        SignalStrategy,
        cash=10_000.0,
        commission=0.001,
        exclusive_orders=True,
        finalize_trades=True,
        trade_on_close=False,
    ).run()
    theirs = stats["_trades"]

    assert len(ours) == len(theirs)
    assert len(ours) >= 5

    last_index = len(ours) - 1
    for index, (ours_trade, theirs_trade) in enumerate(zip(ours, theirs.itertuples(), strict=True)):
        assert ours_trade.entry_time == theirs_trade.EntryTime
        assert ours_trade.exit_time == theirs_trade.ExitTime
        assert ours_trade.entry_price == pytest.approx(float(theirs_trade.EntryPrice), rel=1e-12)
        assert ours_trade.bars_held == int(theirs_trade.ExitBar - theirs_trade.EntryBar)
        if index == last_index:
            # Intentional convention difference: final close price is the last
            # bar's close here and the last bar's open in backtesting.py.
            assert ours_trade.forced_close is True
            continue
        assert ours_trade.exit_price == pytest.approx(float(theirs_trade.ExitPrice), rel=1e-12)
        assert ours_trade.return_pct == pytest.approx(float(theirs_trade.ReturnPct) * 100.0, abs=0.03)


def test_backtesting_py_signal_strategy_uses_next_bar_open() -> None:
    """Guards the compatibility assumption used by the parity test above."""
    df = _make_ohlcv(count=40, seed=3)
    signal_index = 10
    signals = pd.Series(0, index=df.index, dtype=int)
    signals.loc[df.index[signal_index]] = 1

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

    stats = Backtest(
        df.rename(columns=str.title),
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        finalize_trades=True,
    ).run()
    trades: Any = stats["_trades"]

    assert len(trades) == 1
    assert trades.iloc[0]["EntryTime"] == df.index[signal_index + 1]
    assert trades.iloc[0]["EntryPrice"] == pytest.approx(float(df["open"].iloc[signal_index + 1]))
