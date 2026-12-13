import math

import numpy as np
import pandas as pd
import pytest

from crypto_backtester.engine import (
    Trade,
    compute_buy_hold_equity,
    compute_metrics,
    run_backtest,
    validate_candle_data_integrity,
)


def make_df(
    opens: list[float],
    closes: list[float],
    signals: list[int] | None = None,
) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(opens), freq="D", tz="UTC")
    prices = {
        "open": opens,
        "high": [max(o, c) + 1 for o, c in zip(opens, closes)],
        "low": [min(o, c) - 1 for o, c in zip(opens, closes)],
        "close": closes,
        "volume": [1.0] * len(opens),
    }
    if signals is not None:
        prices["signal"] = signals
    return pd.DataFrame(prices, index=index)


def make_trade(
    entry: str,
    exit_: str,
    entry_price: float,
    exit_price: float,
    pnl: float,
    return_pct: float,
    bars_held: int,
) -> Trade:
    return Trade(
        entry_time=pd.Timestamp(entry, tz="UTC"),
        entry_price=entry_price,
        exit_time=pd.Timestamp(exit_, tz="UTC"),
        exit_price=exit_price,
        pnl=pnl,
        return_pct=return_pct,
        fees=1.0,
        estimated_slippage=0.5,
        forced_close=False,
        bars_held=bars_held,
    )


def test_buy_hold_applies_allocation() -> None:
    df = make_df([100.0, 100.0, 100.0], [100.0, 110.0, 120.0])

    half = compute_buy_hold_equity(df, 1000.0, 0.0, 0.0, allocation=0.5)
    full = compute_buy_hold_equity(df, 1000.0, 0.0, 0.0, allocation=1.0)

    assert half.tolist() == [1000.0, 1050.0, 1100.0]
    assert full.tolist() == [1000.0, 1100.0, 1200.0]


def test_sortino_uses_standard_downside_deviation() -> None:
    returns = np.array([0.0, -0.01, 0.0, -0.02, 0.015, 0.0, -0.005, 0.01])
    equity = 10_000.0 * np.cumprod(1.0 + returns)
    index = pd.date_range("2024-01-01", periods=len(returns), freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "equity": equity,
            "buy_hold_equity": equity,
            "signal": 1,
        },
        index=index,
    )

    metrics = compute_metrics(df, [], starting_cash=10_000.0, avg_bar_seconds=86_400.0)

    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    expected = float(returns.mean() / downside * np.sqrt(365.25))
    assert metrics["sortino_ratio"] == pytest.approx(expected)


def test_backtest_executes_at_next_bar_open() -> None:
    df = make_df(
        opens=[100.0, 100.0, 110.0, 120.0],
        closes=[100.0, 105.0, 115.0, 120.0],
        signals=[1, 1, 0, 0],
    )

    result, trades = run_backtest(
        df,
        starting_cash=1000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
        allocation=0.5,
        initial_signal=False,
    )

    assert result["equity"].tolist() == [1000.0, 1025.0, 1075.0, 1100.0]
    assert len(trades) == 1
    trade = trades[0]
    assert trade.entry_time == df.index[1]
    assert trade.exit_time == df.index[3]
    assert trade.pnl == pytest.approx(100.0)
    assert trade.return_pct == pytest.approx(20.0)
    assert trade.forced_close is False
    assert trade.bars_held == 2


def test_backtest_entry_signal_uses_previous_bar() -> None:
    df = make_df(
        opens=[100.0, 100.0, 100.0],
        closes=[100.0, 110.0, 120.0],
        signals=[1, 1, 1],
    )

    result, trades = run_backtest(
        df,
        starting_cash=1000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
        allocation=1.0,
        initial_signal=False,
    )

    assert len(trades) == 1
    assert trades[0].entry_time == df.index[1]
    assert trades[0].entry_price == pytest.approx(100.0)
    assert trades[0].forced_close is True
    assert result["equity"].iloc[-1] == pytest.approx(1200.0)


def test_backtest_applies_fees_and_slippage() -> None:
    df = make_df(
        opens=[100.0, 100.0, 110.0],
        closes=[100.0, 105.0, 110.0],
        signals=[1, 0, 0],
    )
    fee_rate = 0.001
    slippage_rate = 0.01

    result, trades = run_backtest(
        df,
        starting_cash=1000.0,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        allocation=1.0,
        initial_signal=False,
    )

    buy_price = 100.0 * (1.0 + slippage_rate)
    holdings = (1000.0 - 1000.0 * fee_rate) / buy_price
    sell_price = 110.0 * (1.0 - slippage_rate)
    proceeds = holdings * sell_price
    exit_fee = proceeds * fee_rate
    expected_final = proceeds - exit_fee

    assert result["equity"].iloc[-1] == pytest.approx(expected_final)
    assert trades[0].fees == pytest.approx(1000.0 * fee_rate + exit_fee)
    assert trades[0].estimated_slippage > 0


def test_forced_close_uses_final_close() -> None:
    df = make_df(
        opens=[100.0, 110.0],
        closes=[105.0, 120.0],
        signals=[1, 1],
    )

    result, trades = run_backtest(
        df,
        starting_cash=1000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
        allocation=1.0,
        initial_signal=True,
    )

    assert len(trades) == 1
    assert trades[0].forced_close is True
    assert trades[0].exit_time == df.index[-1]
    assert result["equity"].iloc[-1] == pytest.approx(1200.0)


def test_metrics_keep_cagr_and_calmar_when_gaps_exist() -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    equity = pd.Series([1000.0, 900.0, 950.0], index=index)
    df = pd.DataFrame(
        {
            "equity": equity,
            "buy_hold_equity": equity,
            "signal": 1,
        }
    )

    metrics = compute_metrics(df, [], starting_cash=1000.0, avg_bar_seconds=86_400.0, has_gaps=True)

    years = 2 / 365.25
    expected_cagr = ((950.0 / 1000.0) ** (1 / years) - 1) * 100
    assert metrics["cagr_pct"] == pytest.approx(expected_cagr)
    assert metrics["calmar_ratio"] == pytest.approx(expected_cagr / 10.0)
    assert math.isnan(metrics["annualized_volatility_pct"])
    assert math.isnan(metrics["sharpe_ratio"])
    assert math.isnan(metrics["sortino_ratio"])
    assert math.isnan(metrics["longest_underwater_days"])
    assert math.isnan(metrics["alpha_pct"])
    assert math.isnan(metrics["beta"])
    assert metrics["max_drawdown_pct"] == pytest.approx(-10.0)
    assert metrics["avg_drawdown_pct"] == pytest.approx(-7.5)
    assert metrics["longest_underwater_bars"] == 2


def test_metrics_with_no_trades() -> None:
    index = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    equity = pd.Series([1000.0, 1000.0], index=index)
    df = pd.DataFrame(
        {
            "equity": equity,
            "buy_hold_equity": equity,
            "signal": 0,
        }
    )

    metrics = compute_metrics(df, [], starting_cash=1000.0, avg_bar_seconds=86_400.0)

    assert metrics["num_trades"] == 0
    assert metrics["win_rate_pct"] == 0.0
    assert metrics["best_trade_pct"] is None
    assert metrics["worst_trade_pct"] is None
    assert metrics["total_fees"] == 0.0
    assert metrics["expectancy"] == 0.0
    assert metrics["sqn"] != metrics["sqn"]  # NaN
    assert isinstance(metrics["equity_curve"], pd.DataFrame)


def test_extended_trade_statistics() -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    equity = pd.Series([1000.0, 1010.0, 1000.0], index=index)
    df = pd.DataFrame(
        {
            "equity": equity,
            "buy_hold_equity": equity,
            "signal": 1,
            "in_market": [True, True, False],
        }
    )
    trades = [
        make_trade("2024-01-01", "2024-01-02", 100.0, 110.0, 100.0, 10.0, 2),
        make_trade("2024-01-02", "2024-01-03", 110.0, 104.5, -50.0, -5.0, 4),
    ]

    metrics = compute_metrics(df, trades, starting_cash=1000.0, avg_bar_seconds=86_400.0)

    assert metrics["num_trades"] == 2
    assert metrics["num_wins"] == 1
    assert metrics["num_losses"] == 1
    assert metrics["win_rate_pct"] == pytest.approx(50.0)
    assert metrics["payoff_ratio"] == pytest.approx(2.0)
    assert metrics["kelly_pct"] == pytest.approx(25.0)
    assert metrics["expectancy"] == pytest.approx(25.0)
    assert metrics["expectancy_pct"] == pytest.approx(2.5)
    assert metrics["profit_factor"] == pytest.approx(2.0)

    expected_sqn = float(np.sqrt(2) * 0.025 / np.std([0.1, -0.05], ddof=1))
    assert metrics["sqn"] == pytest.approx(expected_sqn)
    assert metrics["avg_trade_duration_bars"] == pytest.approx(3.0)
    assert metrics["avg_trade_duration_days"] == pytest.approx(1.0)
    assert metrics["median_trade_duration_days"] == pytest.approx(1.0)
    assert metrics["time_in_market_pct"] == pytest.approx(200.0 / 3.0)
    assert metrics["total_fees"] == pytest.approx(2.0)
    assert metrics["total_slippage"] == pytest.approx(1.0)
    assert metrics["beta"] == pytest.approx(1.0)
    assert metrics["alpha_pct"] == pytest.approx(0.0, abs=1e-9)


def test_trade_winner_property() -> None:
    winner = make_trade("2024-01-01", "2024-01-02", 100.0, 110.0, 10.0, 10.0, 1)
    assert winner.winner is True


def test_validate_rejects_invalid_candles() -> None:
    df = make_df([100.0, 100.0], [100.0, 100.0])
    df.loc[df.index[0], "high"] = 50.0

    with pytest.raises(SystemExit, match="invalid row"):
        validate_candle_data_integrity(df)


def test_validate_can_drop_invalid_candles() -> None:
    df = make_df([100.0, 100.0, 100.0], [100.0, 100.0, 100.0])
    df.loc[df.index[1], "close"] = float("nan")

    cleaned = validate_candle_data_integrity(df, skip_invalid=True)

    assert len(cleaned) == 2
    assert df.index[1] not in cleaned.index


def test_validate_repairs_duplicates_and_sorting_when_skipping() -> None:
    df = make_df([100.0, 101.0, 102.0], [100.0, 101.0, 102.0])
    duplicated = pd.concat([df.iloc[[1]], df])
    shuffled = duplicated.iloc[[2, 0, 1, 3]]

    cleaned = validate_candle_data_integrity(shuffled, skip_invalid=True)

    assert cleaned.index.is_monotonic_increasing
    assert not cleaned.index.duplicated().any()
    assert len(cleaned) == 3


def test_validate_rejects_missing_columns() -> None:
    df = pd.DataFrame({"open": [1.0]}, index=pd.date_range("2024-01-01", periods=1, tz="UTC"))
    with pytest.raises(SystemExit, match="missing required column"):
        validate_candle_data_integrity(df)
