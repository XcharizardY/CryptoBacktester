"""Trading strategy, backtesting engine, and performance metrics."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from crypto_backtester.constants import OHLCV_COLUMNS, SECONDS_PER_DAY, SECONDS_PER_YEAR


@dataclass
class Trade:
    """Individual trade execution record."""

    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    pnl: float
    return_pct: float
    fees: float
    estimated_slippage: float
    forced_close: bool
    bars_held: int = 0

    @property
    def winner(self) -> bool:
        """Return True if trade closed with positive profit."""
        return self.pnl > 0


def validate_candle_data_integrity(df: pd.DataFrame, *, skip_invalid: bool = False) -> pd.DataFrame:
    """Validate OHLCV structure, optionally dropping malformed rows.

    By default any corruption aborts the run. With ``skip_invalid=True``,
    duplicate/unsorted rows are repaired and malformed rows are dropped with a
    warning; the normal gap checks still apply to the cleaned frame.
    """
    if df.empty:
        raise SystemExit("No candle data available to validate.")

    missing = [column for column in OHLCV_COLUMNS if column not in df.columns]
    if missing:
        raise SystemExit(f"Candle data is missing required column(s): {', '.join(missing)}.")

    if df.index.duplicated().any():
        if not skip_invalid:
            raise SystemExit("Duplicate timestamps found in loaded candles - data integrity issue.")
        before = len(df)
        df = df.loc[~df.index.duplicated(keep="first")].copy()
        print(f"WARNING: dropped {before - len(df)} duplicate candle row(s).")

    if not df.index.is_monotonic_increasing:
        if not skip_invalid:
            raise SystemExit("Candle data is not sorted by time.")
        df = df.sort_index()
        print("WARNING: candle data was not sorted; sorted it before validation.")

    columns = list(OHLCV_COLUMNS)
    values = df[columns].to_numpy(dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    open_ = df["open"].to_numpy()
    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()

    valid = finite
    valid &= high >= low
    valid &= (open_ >= low) & (open_ <= high)
    valid &= (close >= low) & (close <= high)
    valid &= (open_ > 0) & (high > 0) & (low > 0) & (close > 0)
    valid &= volume >= 0

    if not bool(valid.all()):
        invalid_count = int((~valid).sum())
        if not skip_invalid:
            raise SystemExit(
                f"Candle data contains {invalid_count} invalid row(s) "
                "(non-finite values, high < low, open/close outside high/low, non-positive prices, "
                "or negative volume)."
            )
        df = df.loc[valid].copy()
        print(f"WARNING: dropped {invalid_count} invalid candle row(s).")
        if df.empty:
            raise SystemExit("No valid candle rows remain after --skip-invalid-candles.")

    return df


def add_moving_averages(df: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    """Compute rolling simple moving averages for fast and slow periods."""
    df = df.copy()
    df["ma_fast"] = df["close"].rolling(fast).mean()
    df["ma_slow"] = df["close"].rolling(slow).mean()
    return df


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Generate binary trading signals (1 when fast MA > slow MA, else 0)."""
    df = df.copy()
    df["signal"] = (df["ma_fast"] > df["ma_slow"]).astype(int)
    return df


def compute_buy_hold_equity(
    df: pd.DataFrame,
    starting_cash: float,
    fee_rate: float,
    slippage_rate: float,
    allocation: float = 1.0,
) -> pd.Series:
    """Compute benchmark equity curve adhering to the specified portfolio allocation."""
    if df.empty:
        return pd.Series(dtype=np.float64)

    spend = starting_cash * allocation
    unallocated_cash = starting_cash - spend

    entry_price = float(df["open"].iloc[0]) * (1.0 + slippage_rate)
    entry_fee = spend * fee_rate
    holdings = (spend - entry_fee) / entry_price

    close_series = df["close"]
    equity = unallocated_cash + holdings * close_series

    exit_price = float(close_series.iloc[-1]) * (1.0 - slippage_rate)
    exit_proceeds = holdings * exit_price
    exit_fee = exit_proceeds * fee_rate
    equity.iloc[-1] = unallocated_cash + (exit_proceeds - exit_fee)
    return equity


def run_backtest(
    df: pd.DataFrame,
    starting_cash: float,
    fee_rate: float,
    slippage_rate: float,
    allocation: float,
    initial_signal: bool = False,
) -> tuple[pd.DataFrame, list[Trade]]:
    """Execute vector-accelerated backtest simulation using NumPy arrays."""
    n = len(df)
    if n == 0:
        df_out = df.copy()
        df_out["equity"] = pd.Series(dtype=np.float64)
        df_out["buy_hold_equity"] = pd.Series(dtype=np.float64)
        df_out["in_market"] = pd.Series(dtype=bool)
        return df_out, []

    opens = df["open"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    signals = df["signal"].to_numpy(dtype=bool)
    timestamps = df.index

    cash = float(starting_cash)
    holdings = 0.0
    position_entry_idx = -1
    position_entry_price = 0.0
    position_cash_used = 0.0
    position_entry_fee = 0.0
    position_entry_slippage = 0.0

    equity_curve = np.empty(n, dtype=np.float64)
    held_flags = np.zeros(n, dtype=bool)
    trades: list[Trade] = []

    for i in range(n):
        open_price = opens[i]
        want_in_position = initial_signal if i == 0 else signals[i - 1]

        if want_in_position and position_entry_idx < 0:
            buy_price = open_price * (1.0 + slippage_rate)
            spend = cash * allocation
            fee_cost = spend * fee_rate
            holdings = (spend - fee_cost) / buy_price
            cash -= spend

            position_entry_idx = i
            position_entry_price = buy_price
            position_cash_used = spend
            position_entry_fee = fee_cost
            position_entry_slippage = holdings * open_price * slippage_rate

        elif not want_in_position and position_entry_idx >= 0:
            exit_price = open_price * (1.0 - slippage_rate)
            proceeds = holdings * exit_price
            exit_fee = proceeds * fee_rate
            net_proceeds = proceeds - exit_fee
            pnl = net_proceeds - position_cash_used

            trades.append(
                Trade(
                    entry_time=timestamps[position_entry_idx],
                    entry_price=position_entry_price,
                    exit_time=timestamps[i],
                    exit_price=exit_price,
                    pnl=pnl,
                    return_pct=(pnl / position_cash_used) * 100.0,
                    fees=position_entry_fee + exit_fee,
                    estimated_slippage=position_entry_slippage + holdings * open_price * slippage_rate,
                    forced_close=False,
                    bars_held=i - position_entry_idx,
                )
            )
            cash += net_proceeds
            holdings = 0.0
            position_entry_idx = -1

        held_flags[i] = holdings > 0.0
        equity_curve[i] = cash + holdings * closes[i]

    if position_entry_idx >= 0:
        exit_price = closes[-1] * (1.0 - slippage_rate)
        proceeds = holdings * exit_price
        exit_fee = proceeds * fee_rate
        net_proceeds = proceeds - exit_fee
        pnl = net_proceeds - position_cash_used

        trades.append(
            Trade(
                entry_time=timestamps[position_entry_idx],
                entry_price=position_entry_price,
                exit_time=timestamps[-1],
                exit_price=exit_price,
                pnl=pnl,
                return_pct=(pnl / position_cash_used) * 100.0,
                fees=position_entry_fee + exit_fee,
                estimated_slippage=position_entry_slippage + holdings * closes[-1] * slippage_rate,
                forced_close=True,
                bars_held=n - 1 - position_entry_idx,
            )
        )
        cash += net_proceeds
        equity_curve[-1] = cash

    df_out = df.copy()
    df_out["equity"] = equity_curve
    df_out["buy_hold_equity"] = compute_buy_hold_equity(
        df,
        starting_cash,
        fee_rate,
        slippage_rate,
        allocation=allocation,
    )
    df_out["in_market"] = held_flags
    return df_out, trades


def _underwater_stats(drawdown: np.ndarray) -> tuple[int, float, int, int]:
    """Return longest/mean underwater streak and first/last underwater indices."""
    underwater = drawdown < 0
    if not bool(underwater.any()):
        return 0, 0.0, 0, 0

    padded = np.concatenate(([False], underwater, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    lengths = ends - starts
    return int(np.max(lengths)), float(lengths.mean()), int(starts[0]), int(ends[-1])


def compute_metrics(
    df: pd.DataFrame,
    trades: Sequence[Trade],
    starting_cash: float,
    avg_bar_seconds: float,
    has_gaps: bool = False,
    initial_signal: bool = False,
) -> dict[str, Any]:
    """Calculate portfolio performance, risk-adjusted returns, and trade metrics."""
    final_equity = float(df["equity"].iloc[-1])
    buy_hold_final = float(df["buy_hold_equity"].iloc[-1])
    total_return_pct = (final_equity / starting_cash - 1) * 100
    buy_hold_return_pct = (buy_hold_final / starting_cash - 1) * 100

    bar_returns = df["equity"].pct_change().fillna(0)
    bench_returns = df["buy_hold_equity"].pct_change().fillna(0)
    returns_arr = bar_returns.to_numpy(dtype=np.float64)
    bench_arr = bench_returns.to_numpy(dtype=np.float64)
    bars_per_year = SECONDS_PER_YEAR / avg_bar_seconds if avg_bar_seconds > 0 else float("nan")

    elapsed_seconds = (df.index[-1] - df.index[0]).total_seconds()
    years = elapsed_seconds / SECONDS_PER_YEAR if elapsed_seconds > 0 else float("nan")

    running_max = df["equity"].cummax()
    drawdown = (df["equity"] - running_max) / running_max
    drawdown_arr = drawdown.to_numpy(dtype=np.float64)
    max_drawdown_pct = float(drawdown_arr.min() * 100)
    negative_drawdown = drawdown_arr[drawdown_arr < 0]
    avg_drawdown_pct = float(negative_drawdown.mean() * 100) if negative_drawdown.size else 0.0

    max_dd_streak, avg_dd_streak, _, _ = _underwater_stats(drawdown_arr)

    if years > 0 and final_equity > 0 and starting_cash > 0:
        cagr_pct = ((final_equity / starting_cash) ** (1 / years) - 1) * 100
    else:
        cagr_pct = float("nan")

    if max_drawdown_pct < 0 and np.isfinite(cagr_pct):
        calmar_ratio = cagr_pct / abs(max_drawdown_pct)
    elif max_drawdown_pct == 0 and cagr_pct > 0:
        calmar_ratio = float("inf")
    else:
        calmar_ratio = float("nan")

    if has_gaps:
        vol_annual_pct = float("nan")
        sharpe = float("nan")
        sortino = float("nan")
        longest_underwater_days = float("nan")
        avg_underwater_days = float("nan")
        alpha_pct = float("nan")
        beta = float("nan")
    else:
        returns_std = float(bar_returns.std())
        vol_annual_pct = returns_std * np.sqrt(bars_per_year) * 100 if np.isfinite(bars_per_year) else float("nan")

        sharpe = (
            float(bar_returns.mean()) / returns_std * np.sqrt(bars_per_year)
            if returns_std > 0 and np.isfinite(bars_per_year)
            else float("nan")
        )

        # Standard Sortino formula: square root of the mean of squared negative returns over all bars.
        negative_returns = np.minimum(returns_arr, 0.0)
        downside_dev = float(np.sqrt(np.mean(negative_returns**2)))
        sortino = (
            float(bar_returns.mean()) / downside_dev * np.sqrt(bars_per_year)
            if downside_dev > 0 and np.isfinite(bars_per_year)
            else float("nan")
        )

        longest_underwater_days = (
            max_dd_streak * avg_bar_seconds / SECONDS_PER_DAY if avg_bar_seconds > 0 else float("nan")
        )
        avg_underwater_days = avg_dd_streak * avg_bar_seconds / SECONDS_PER_DAY if avg_bar_seconds > 0 else float("nan")

        bench_variance = float(np.var(bench_arr, ddof=1)) if len(bench_arr) > 1 else 0.0
        if bench_variance > 0:
            beta = float(np.cov(returns_arr, bench_arr, ddof=1)[0, 1] / bench_variance)
            alpha_pct = (float(returns_arr.mean()) - beta * float(bench_arr.mean())) * bars_per_year * 100
        else:
            beta = float("nan")
            alpha_pct = float("nan")

    if "in_market" in df.columns:
        time_in_market_pct = float(df["in_market"].mean() * 100)
    else:
        position_series = df["signal"].shift(1).fillna(int(initial_signal))
        time_in_market_pct = float(position_series.mean() * 100)

    num_trades = len(trades)
    trade_returns_pct = np.array([trade.return_pct for trade in trades], dtype=np.float64)
    trade_returns = trade_returns_pct / 100.0
    trade_pnls = np.array([trade.pnl for trade in trades], dtype=np.float64)
    winning_returns = trade_returns_pct[trade_returns_pct > 0]
    losing_returns = trade_returns_pct[trade_returns_pct < 0]

    num_wins = int(winning_returns.size)
    num_losses = int(losing_returns.size)
    win_rate = num_wins / num_trades if num_trades else 0.0
    win_rate_pct = win_rate * 100

    gross_profit = float(trade_pnls[trade_pnls > 0].sum()) if num_trades else 0.0
    gross_loss = abs(float(trade_pnls[trade_pnls < 0].sum())) if num_trades else 0.0
    if gross_loss:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else float("nan")

    avg_win_pct = float(winning_returns.mean()) if num_wins else 0.0
    avg_loss_pct = float(losing_returns.mean()) if num_losses else 0.0
    if num_wins and num_losses and avg_loss_pct < 0:
        payoff_ratio = avg_win_pct / abs(avg_loss_pct)
        kelly_pct = (win_rate - (1 - win_rate) / payoff_ratio) * 100
    elif num_wins and not num_losses:
        payoff_ratio = float("inf")
        kelly_pct = 100.0
    else:
        payoff_ratio = float("nan")
        kelly_pct = float("nan")

    expectancy = float(trade_pnls.mean()) if num_trades else 0.0
    expectancy_pct = float(trade_returns_pct.mean()) if num_trades else 0.0

    if num_trades > 1:
        trade_std = float(np.std(trade_returns, ddof=1))
        sqn = float(np.sqrt(num_trades) * trade_returns.mean() / trade_std) if trade_std > 0 else float("nan")
    else:
        sqn = float("nan")

    durations_days = np.array(
        [(trade.exit_time - trade.entry_time).total_seconds() / SECONDS_PER_DAY for trade in trades],
        dtype=np.float64,
    )
    avg_trade_duration_bars = float(np.mean([trade.bars_held for trade in trades])) if num_trades else 0.0
    avg_trade_duration_days = float(durations_days.mean()) if num_trades else 0.0
    median_trade_duration_days = float(np.median(durations_days)) if num_trades else 0.0

    best_trade = max(trades, key=lambda trade: trade.return_pct) if trades else None
    worst_trade = min(trades, key=lambda trade: trade.return_pct) if trades else None

    return {
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "buy_hold_final_equity": buy_hold_final,
        "buy_hold_return_pct": buy_hold_return_pct,
        "outperformance_pct": total_return_pct - buy_hold_return_pct,
        "cagr_pct": cagr_pct,
        "calmar_ratio": calmar_ratio,
        "annualized_volatility_pct": vol_annual_pct,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "alpha_pct": alpha_pct,
        "beta": beta,
        "max_drawdown_pct": max_drawdown_pct,
        "avg_drawdown_pct": avg_drawdown_pct,
        "longest_underwater_bars": max_dd_streak,
        "longest_underwater_days": longest_underwater_days,
        "avg_underwater_bars": avg_dd_streak,
        "avg_underwater_days": avg_underwater_days,
        "time_in_market_pct": time_in_market_pct,
        "num_trades": num_trades,
        "num_wins": num_wins,
        "num_losses": num_losses,
        "win_rate_pct": win_rate_pct,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "kelly_pct": kelly_pct,
        "expectancy": expectancy,
        "expectancy_pct": expectancy_pct,
        "sqn": sqn,
        "avg_trade_duration_bars": avg_trade_duration_bars,
        "avg_trade_duration_days": avg_trade_duration_days,
        "median_trade_duration_days": median_trade_duration_days,
        "best_trade_pct": best_trade.return_pct if best_trade else None,
        "worst_trade_pct": worst_trade.return_pct if worst_trade else None,
        "total_fees": sum(trade.fees for trade in trades),
        "total_slippage": sum(trade.estimated_slippage for trade in trades),
        "equity_curve": df[["equity", "buy_hold_equity"]],
    }
