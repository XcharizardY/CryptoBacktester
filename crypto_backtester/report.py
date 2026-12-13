"""Reporting, visualization, and export utilities."""

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_backtester.constants import _fmt_ts, _run_base_name, _safe_filename
from crypto_backtester.engine import Trade
from crypto_backtester.optimize import OptimizationResult


def _fmt(value: Any, suffix: str = "", decimals: int = 2) -> str:
    """Format floating point numbers for clean console output."""
    if value is None:
        return "n/a"

    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)

    if math.isnan(number):
        return "n/a"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return f"{number:,.{decimals}f}{suffix}"


def _clean_json_floats(value: Any) -> Any:
    """Recursively convert NumPy scalars and non-finite floats to JSON-compliant objects."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean_json_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json_floats(item) for item in value]
    return value


def _format_gap_preview(gaps: Sequence[tuple[int, int]], limit: int) -> str:
    """Format a truncated preview string of missing timestamp intervals."""
    preview = ", ".join(f"{_fmt_ts(start)} -> {_fmt_ts(end)}" for start, end in gaps[:limit])
    if len(gaps) > limit:
        preview += f" (+{len(gaps) - limit} more)"
    return preview


def print_report(
    symbol: str,
    timeframe: str,
    strategy_label: str,
    results: dict[str, Any],
    has_eval_gaps: bool,
    has_warmup_gaps: bool,
    title_suffix: str = "",
) -> None:
    """Print a backtest performance summary to standard output."""
    gap_note = " (Omitted due to data gaps)" if has_eval_gaps else ""
    alpha_note = " (Omitted due to data gaps)" if has_eval_gaps else ""

    print("\n" + "=" * 68)
    print(f"  {symbol}  ({timeframe}) - {strategy_label}{title_suffix}")
    print("=" * 68)
    print(f"  Final equity:               ${_fmt(results['final_equity'])}")
    print(f"  Strategy return:            {_fmt(results['total_return_pct'], '%')}")
    print(f"  Buy & hold return (net):    {_fmt(results['buy_hold_return_pct'], '%')}")
    print(f"  Outperformance:             {_fmt(results['outperformance_pct'], '%')}")
    print(f"  CAGR:                       {_fmt(results['cagr_pct'], '%')}")
    print(f"  Calmar ratio:               {_fmt(results['calmar_ratio'])}")
    print(f"  Annualized volatility:      {_fmt(results['annualized_volatility_pct'], '%')}{gap_note}")
    print(f"  Sharpe ratio:               {_fmt(results['sharpe_ratio'])}{gap_note}")
    print(f"  Sortino ratio:              {_fmt(results['sortino_ratio'])}{gap_note}")
    print(f"  Alpha (annualized):         {_fmt(results['alpha_pct'], '%')}{alpha_note}")
    print(f"  Beta vs buy & hold:         {_fmt(results['beta'])}{alpha_note}")
    print(f"  Max drawdown:               {_fmt(results['max_drawdown_pct'], '%')}")
    print(f"  Average drawdown:           {_fmt(results['avg_drawdown_pct'], '%')}")
    print(
        f"  Longest time underwater:    {results['longest_underwater_bars']} bars "
        f"(~{_fmt(results['longest_underwater_days'], ' days')}){gap_note}"
    )
    print(
        f"  Average time underwater:    {_fmt(results['avg_underwater_bars'])} bars "
        f"(~{_fmt(results['avg_underwater_days'], ' days')}){gap_note}"
    )
    print(f"  Time in market:             {_fmt(results['time_in_market_pct'], '%')}")
    print("-" * 68)
    print(
        f"  Number of trades:           {results['num_trades']} "
        f"({results['num_wins']} wins / {results['num_losses']} losses)"
    )
    print(f"  Win rate:                   {_fmt(results['win_rate_pct'], '%')}")
    print(f"  Profit factor:              {_fmt(results['profit_factor'])}")
    print(f"  Payoff ratio:               {_fmt(results['payoff_ratio'])}")
    print(f"  Kelly fraction:             {_fmt(results['kelly_pct'], '%')}")
    print(f"  Expectancy per trade:       ${_fmt(results['expectancy'])} ({_fmt(results['expectancy_pct'], '%')})")
    print(f"  SQN:                        {_fmt(results['sqn'])}")
    print(
        f"  Avg trade duration:         {_fmt(results['avg_trade_duration_bars'])} bars / "
        f"{_fmt(results['avg_trade_duration_days'], ' days')}"
    )
    print(f"  Median trade duration:      {_fmt(results['median_trade_duration_days'], ' days')}")
    print(f"  Best trade:                 {_fmt(results['best_trade_pct'], '%')}")
    print(f"  Worst trade:                {_fmt(results['worst_trade_pct'], '%')}")
    print(f"  Total fees paid:            ${_fmt(results['total_fees'])}")
    print(f"  Est. total slippage:        ${_fmt(results['total_slippage'])}")
    print("-" * 68)

    if has_eval_gaps:
        print("  CAGR, Calmar, drawdown depth, and trade statistics remain available.")
        print("  Volatility/Sharpe/Sortino/alpha and underwater-day estimates were")
        print("  omitted because gaps were allowed and present in the data.")
    else:
        print("  Sharpe/Sortino assume a 0% risk-free rate and evenly spaced bars.")
        if has_warmup_gaps:
            print("  * Note: Warmup data contained gaps. Initial indicators may be slightly skewed.")
    print("  Exposure counts bars where the strategy actually held a position.")
    print("=" * 68 + "\n")


def print_stress_report(
    stress_metrics: dict[str, Any],
    multiplier: float,
    symbol: str | None = None,
) -> None:
    """Print the fee stress-test result."""
    label = f" - {symbol}" if symbol else ""
    print("-" * 68)
    print(f"  {multiplier:g}x fee stress test{label}")
    print(
        f"  Return {_fmt(stress_metrics['total_return_pct'], '%')} | "
        f"Buy & hold {_fmt(stress_metrics['buy_hold_return_pct'], '%')} | "
        f"Max DD {_fmt(stress_metrics['max_drawdown_pct'], '%')} | "
        f"Trades {stress_metrics['num_trades']}"
    )
    print("-" * 68 + "\n")


def print_optimization_report(
    result: OptimizationResult,
    train_metrics: Mapping[str, dict[str, Any]],
    test_metrics: Mapping[str, dict[str, Any]],
) -> None:
    """Print the best parameters, top trials, and held-out results."""
    print("\n" + "=" * 78)
    print(
        f"  Optimization objective: {result.objective} | "
        f"combinations: {result.evaluated} | passed: {result.passed}"
    )
    print(f"  Best parameters: {result.best_params}")
    print("=" * 78)
    print(f"  {'Rank':<5} {'Score':>10}  Parameters")
    for index, trial in enumerate(result.trials, start=1):
        print(f"  {index:<5} {_fmt(trial.score):>10}  {trial.params}")

    print("-" * 78)
    for symbol in train_metrics:
        train = train_metrics[symbol]
        test = test_metrics.get(symbol, {})
        print(
            f"  {symbol}: train return {_fmt(train.get('total_return_pct'), '%')}, "
            f"test return {_fmt(test.get('total_return_pct'), '%')}, "
            f"test Sharpe {_fmt(test.get('sharpe_ratio'))}, "
            f"test trades {test.get('num_trades', 0)}"
        )
    print("=" * 78 + "\n")


def print_multi_summary(results_by_symbol: Mapping[str, dict[str, Any]], title: str = "Summary") -> None:
    """Print a compact comparison across multiple symbols."""
    print("\n" + "=" * 96)
    print(f"  {title}")
    print(
        f"  {'Symbol':<14} {'Return':>10} {'Buy & hold':>12} {'Excess':>10} "
        f"{'Max DD':>10} {'Sharpe':>9} {'Trades':>8}"
    )
    print("=" * 96)
    for symbol, metrics in results_by_symbol.items():
        print(
            f"  {symbol:<14} {_fmt(metrics['total_return_pct'], '%'):>10} "
            f"{_fmt(metrics['buy_hold_return_pct'], '%'):>12} "
            f"{_fmt(metrics['outperformance_pct'], '%'):>10} "
            f"{_fmt(metrics['max_drawdown_pct'], '%'):>10} "
            f"{_fmt(metrics['sharpe_ratio']):>9} "
            f"{metrics['num_trades']:>8}"
        )
    print("=" * 96 + "\n")


def print_fetch_logs(records: Sequence[dict[str, Any]]) -> None:
    """Print fetch_log records formatted nicely for the terminal."""
    if not records:
        print("No fetch logs found in database.")
        return

    print("\n" + "=" * 100)
    print(
        f"  {'Exchange':<14} {'Symbol':<15} {'TF':<6} "
        f"{'Range Start':<18} {'Range End':<18} {'Fetched At (UTC)'}"
    )
    print("=" * 100)
    for rec in records:
        start_str = _fmt_ts(int(rec["start_ms"]))
        end_str = _fmt_ts(int(rec["end_ms"]))
        print(
            f"  {str(rec['exchange']):<14} {rec['symbol']:<15} {rec['timeframe']:<6} "
            f"{start_str:<18} {end_str:<18} {rec['fetched_at']}"
        )
    print("=" * 100 + "\n")


def save_equity_chart(
    results: dict[str, Any],
    symbol: str,
    out_path: Path,
    trades: Sequence[Trade] | None = None,
    df: pd.DataFrame | None = None,
) -> None:
    """Render and save a static price/equity comparison chart to disk.

    When ``df`` is supplied, a price panel with trade markers is shown above
    the equity curve. Without it, only the equity comparison is drawn, which
    keeps the original public call signature usable.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = results["equity_curve"]
    if df is not None:
        price = df.reindex(curve.index)
        fig, (ax_price, ax) = plt.subplots(
            2,
            1,
            figsize=(12, 8),
            sharex=True,
            gridspec_kw={"height_ratios": [0.6, 0.4]},
        )
        ax_price.plot(price.index, price["close"], label="Close", color="#333333", linewidth=1.0)
        if "ma_fast" in price.columns:
            ax_price.plot(price.index, price["ma_fast"], label="Fast MA", linewidth=1.0)
        if "ma_slow" in price.columns:
            ax_price.plot(price.index, price["ma_slow"], label="Slow MA", linewidth=1.0)
        if trades:
            ax_price.scatter(
                [trade.entry_time for trade in trades],
                [trade.entry_price for trade in trades],
                marker="^",
                color="green",
                s=32,
                label="Entries",
            )
            ax_price.scatter(
                [trade.exit_time for trade in trades],
                [trade.exit_price for trade in trades],
                marker="v",
                color="red",
                s=32,
                label="Exits",
            )
        ax_price.set_title(f"{symbol} - price, trades, strategy vs buy & hold")
        ax_price.set_ylabel("Price")
        ax_price.legend()
    else:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_title(f"{symbol} - strategy vs buy & hold")

    ax.plot(curve.index, curve["equity"], label="Strategy")
    ax.plot(curve.index, curve["buy_hold_equity"], label="Buy & hold (net of costs)", linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_path)
    finally:
        plt.close(fig)
    print(f"Chart saved -> {out_path}")


def save_interactive_chart(
    df: pd.DataFrame,
    results: dict[str, Any],
    trades: Sequence[Trade],
    symbol: str,
    out_path: Path,
    include_plotlyjs: bool = False,
) -> None:
    """Save an interactive candlestick/trade/equity chart as HTML."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise SystemExit("Interactive plots require plotly: pip install plotly") from exc

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.04,
        subplot_titles=(f"{symbol} price and trades", "Equity"),
    )

    figure.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )
    if "ma_fast" in df.columns:
        figure.add_trace(
            go.Scatter(x=df.index, y=df["ma_fast"], name="Fast MA", line={"width": 1.2}),
            row=1,
            col=1,
        )
    if "ma_slow" in df.columns:
        figure.add_trace(
            go.Scatter(x=df.index, y=df["ma_slow"], name="Slow MA", line={"width": 1.2}),
            row=1,
            col=1,
        )
    if trades:
        figure.add_trace(
            go.Scatter(
                x=[trade.entry_time for trade in trades],
                y=[trade.entry_price for trade in trades],
                mode="markers",
                name="Entries",
                marker={"symbol": "triangle-up", "color": "green", "size": 9},
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=[trade.exit_time for trade in trades],
                y=[trade.exit_price for trade in trades],
                mode="markers",
                name="Exits",
                marker={"symbol": "triangle-down", "color": "red", "size": 9},
            ),
            row=1,
            col=1,
        )

    curve = results["equity_curve"]
    figure.add_trace(
        go.Scatter(x=curve.index, y=curve["equity"], name="Strategy equity"),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=curve.index, y=curve["buy_hold_equity"], name="Buy & hold", line={"dash": "dash"}),
        row=2,
        col=1,
    )
    figure.update_layout(
        height=900,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.02, "x": 0},
        margin={"l": 50, "r": 30, "t": 70, "b": 40},
    )
    figure.update_yaxes(title_text="Price", row=1, col=1)
    figure.update_yaxes(title_text="Equity ($)", row=2, col=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(out_path, include_plotlyjs="inline" if include_plotlyjs else "cdn")
    print(f"Interactive chart saved -> {out_path}")


def _result_config(
    args: argparse.Namespace,
    symbol: str,
    effective_end: str | None,
    initial_signal: bool,
    has_warmup_gaps: bool,
    has_eval_gaps: bool,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "symbols": getattr(args, "symbols", None),
        "strategy": getattr(args, "strategy", "ma"),
        "strategy_params": getattr(args, "strategy_params", {}),
        "timeframe": args.timeframe,
        "start": args.start,
        "end": args.end,
        "train_end": getattr(args, "train_end", None),
        "effective_end": effective_end or args.end,
        "refresh": bool(getattr(args, "refresh", False)),
        "skip_invalid_candles": bool(getattr(args, "skip_invalid_candles", False)),
        "fee_stress_multiplier": getattr(args, "fee_stress", 2.0),
        "fast": getattr(args, "fast", None),
        "slow": getattr(args, "slow", None),
        "cash": args.cash,
        "fee": args.fee,
        "slippage": args.slippage,
        "allocation": args.allocation,
        "exchange": args.exchange,
        "allow_gaps": args.allow_gaps,
        "strict_warmup": args.strict_warmup,
        "max_retries": args.max_retries,
        "warmup_bars": getattr(args, "warmup_bars", 0),
        "initial_signal": initial_signal,
        "has_warmup_gaps": has_warmup_gaps,
        "has_eval_gaps": has_eval_gaps,
        "strategy_label": getattr(args, "strategy_label", None),
        "evaluation": getattr(args, "evaluation", "full"),
    }


def save_results(
    results: dict[str, Any],
    trades: Sequence[Trade],
    args: argparse.Namespace,
    db_path: Path,
    run_stamp: str,
    initial_signal: bool,
    has_warmup_gaps: bool,
    has_eval_gaps: bool,
    effective_end: str | None = None,
    symbol: str | None = None,
    stress_metrics: dict[str, Any] | None = None,
    train_metrics: dict[str, Any] | None = None,
) -> None:
    """Persist backtest metrics and trade ledgers as JSON or CSV files."""
    out_dir = db_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = _run_base_name(args, run_stamp, symbol=symbol)

    config = _result_config(
        args,
        symbol or args.symbol,
        effective_end,
        initial_signal,
        has_warmup_gaps,
        has_eval_gaps,
    )
    if stress_metrics is not None:
        config["stress_test"] = {key: value for key, value in stress_metrics.items() if key != "equity_curve"}

    metrics = {key: value for key, value in results.items() if key != "equity_curve"}
    trade_rows = [asdict(trade) for trade in trades]

    if args.output == "json":
        path = out_dir / f"{base}_results.json"
        payload: dict[str, Any] = {
            "config": config,
            "metrics": metrics,
            "trades": trade_rows,
        }
        if train_metrics is not None:
            payload["train_metrics"] = {
                key: value for key, value in train_metrics.items() if key != "equity_curve"
            }
        with path.open("w", encoding="utf-8") as file:
            json.dump(_clean_json_floats(payload), file, indent=2, default=str)
        print(f"Results saved -> {path}")
    elif args.output == "csv":
        path = out_dir / f"{base}_trades.csv"
        columns = list(Trade.__dataclass_fields__)
        pd.DataFrame(trade_rows, columns=columns).to_csv(path, index=False)
        print(f"Trade ledger saved -> {path}")


def save_optimization_results(
    result: OptimizationResult,
    train_metrics: Mapping[str, dict[str, Any]],
    test_metrics: Mapping[str, dict[str, Any]],
    stress_metrics: Mapping[str, dict[str, Any]],
    args: argparse.Namespace,
    db_path: Path,
    run_stamp: str,
    objective: str,
) -> None:
    """Persist optimization trials and in-sample/out-of-sample metrics."""
    if args.output is None:
        return

    out_dir = db_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    strategy_slug = _safe_filename(str(args.strategy)).replace(" ", "_")
    base = f"optimization_{strategy_slug}_{run_stamp}"

    trials = [
        {
            "rank": index,
            "params": trial.params,
            "score": trial.score,
            "symbol_scores": trial.symbol_scores,
        }
        for index, trial in enumerate(result.trials, start=1)
    ]
    payload = _clean_json_floats(
        {
            "config": {
                "strategy": args.strategy,
                "strategy_label": getattr(args, "strategy_label", None),
                "objective": objective,
                "exchange": args.exchange,
                "timeframe": args.timeframe,
                "start": args.start,
                "train_end": args.train_end,
                "end": args.end,
                "fee_stress_multiplier": args.fee_stress,
                "symbols": getattr(args, "symbols", None),
                "optimization_grid": getattr(args, "optimization_grid", None),
                "min_trades": args.min_trades,
                "top": args.top,
                "warmup_bars": getattr(args, "warmup_bars", 0),
                "cash": args.cash,
                "fee": args.fee,
                "slippage": args.slippage,
                "allocation": args.allocation,
                "allow_gaps": args.allow_gaps,
                "skip_invalid_candles": bool(getattr(args, "skip_invalid_candles", False)),
            },
            "best_params": result.best_params,
            "evaluated": result.evaluated,
            "passed": result.passed,
            "trials": trials,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "stress_metrics": stress_metrics,
        }
    )

    if args.output == "json":
        path = out_dir / f"{base}_results.json"
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, default=str)
        print(f"Optimization results saved -> {path}")
    elif args.output == "csv":
        path = out_dir / f"{base}_trials.csv"
        pd.DataFrame(trials).to_csv(path, index=False)
        print(f"Optimization trials saved -> {path}")
