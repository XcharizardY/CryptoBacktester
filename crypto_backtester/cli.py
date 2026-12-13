"""Command-line interface for the historical crypto backtester."""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import ccxt
import numpy as np
import pandas as pd

from crypto_backtester.backtest import BacktestResult, run_strategy_window
from crypto_backtester.constants import DEFAULT_DB_PATH, _date_to_ms, _fmt_ts, _run_base_name
from crypto_backtester.db import (
    adopt_legacy_cache,
    count_legacy_candles,
    get_connection,
    get_fetch_logs,
    load_candles,
)
from crypto_backtester.download import (
    fetch_and_cache,
    find_gaps,
    get_warmup_start,
    resolve_end_ms,
)
from crypto_backtester.engine import validate_candle_data_integrity
from crypto_backtester.exchange import ExchangeProtocol
from crypto_backtester.optimize import (
    OBJECTIVES,
    OptimizationResult,
    optimize_strategy,
    parse_optimization_grid,
)
from crypto_backtester.report import (
    _format_gap_preview,
    print_fetch_logs,
    print_multi_summary,
    print_optimization_report,
    print_report,
    print_stress_report,
    save_equity_chart,
    save_interactive_chart,
    save_optimization_results,
    save_results,
)
from crypto_backtester.strategy import (
    MovingAverageCrossover,
    Strategy,
    create_strategy,
    get_strategy_class,
    parse_strategy_params,
    prepare_strategy,
)

ExchangeFactory = Callable[[str], ExchangeProtocol]


@dataclass
class LoadedSymbol:
    """Validated raw candles and gap flags for one symbol."""

    symbol: str
    df: pd.DataFrame
    warmup_gaps: bool
    eval_gaps: bool
    train_gaps: bool
    test_gaps: bool


@dataclass
class SymbolOutcome:
    """Training, held-out, and stress results for one symbol."""

    train: BacktestResult | None
    primary: BacktestResult
    primary_gaps: bool
    stress: BacktestResult | None


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="crypto-backtester",
        description="Backtest vectorized strategies against cached crypto OHLCV data.",
    )
    parser.add_argument("--symbol", default="BTC/USDT", help="Trading pair, e.g. BTC/USDT")
    parser.add_argument(
        "--symbols",
        nargs="+",
        help="Run several symbols independently, e.g. --symbols BTC/USDT ETH/USDT SOL/USDT",
    )
    parser.add_argument("--timeframe", default="1h", help="Candle size, e.g. 1m, 15m, 1h, 4h, 1d, 1M")
    parser.add_argument(
        "--start",
        help="Start date, YYYY-MM-DD (required unless --fetch-log or --adopt-legacy-cache)",
    )
    parser.add_argument(
        "--end",
        help="End date (exclusive), YYYY-MM-DD (required unless --fetch-log or --adopt-legacy-cache)",
    )
    parser.add_argument(
        "--train-end",
        help="Split date: optimize/fit before it and evaluate the held-out period after it",
    )
    parser.add_argument("--fast", type=int, default=None, help="Fast MA window (MA strategy; default 20)")
    parser.add_argument("--slow", type=int, default=None, help="Slow MA window (MA strategy; default 50)")
    parser.add_argument(
        "--strategy",
        default="ma",
        help="Built-in alias (ma) or module:Class implementing crypto_backtester.strategy.Strategy",
    )
    parser.add_argument(
        "--strategy-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Strategy parameter; repeat for multiple parameters",
    )
    parser.add_argument(
        "--optimize",
        action="append",
        default=[],
        metavar="NAME=RANGE",
        help="Grid-search parameter range, e.g. fast=5:40:5 (requires --train-end)",
    )
    parser.add_argument(
        "--objective",
        choices=OBJECTIVES,
        default="sqn",
        help="Optimization objective (default: sqn)",
    )
    parser.add_argument("--min-trades", type=int, default=0, help="Minimum trades per symbol per trial")
    parser.add_argument("--top", type=int, default=10, help="Number of best trials to print/save")
    parser.add_argument(
        "--warmup-bars",
        type=int,
        default=None,
        help="Minimum pre-start candles for indicator warmup (strategy requirement still applies)",
    )
    parser.add_argument("--cash", type=float, default=10_000.0, help="Starting cash")
    parser.add_argument("--fee", type=float, default=0.001, help="Fee per fill, as a fraction (0.001 = 0.1%%)")
    parser.add_argument("--slippage", type=float, default=0.0005, help="Slippage per fill, as a fraction")
    parser.add_argument("--allocation", type=float, default=1.0, help="Fraction of cash committed per trade, (0-1]")
    parser.add_argument(
        "--fee-stress",
        type=float,
        default=2.0,
        help="Multiplier for the fee stress run (default 2.0; use 1 to disable)",
    )
    parser.add_argument("--exchange", default="binance", help="ccxt exchange id")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to the SQLite database (default: data/market_data.db)",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Retries for a transient exchange request")
    parser.add_argument("--allow-gaps", action="store_true", help="Proceed even if the candle data has missing bars")
    parser.add_argument("--strict-warmup", action="store_true", help="Fail if the warmup period contains data gaps")
    parser.add_argument(
        "--skip-invalid-candles",
        action="store_true",
        help="Drop malformed OHLCV rows instead of aborting (created gaps still need --allow-gaps)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download the requested range instead of using the cache",
    )
    parser.add_argument(
        "--adopt-legacy-cache",
        action="store_true",
        help="Relabel exchange-blind rows from an old cache as --exchange and exit",
    )
    parser.add_argument(
        "--fetch-log",
        action="store_true",
        help="Print recent fetch records for the selected exchange/symbol/timeframe and exit",
    )
    parser.add_argument(
        "--fetch-log-limit",
        type=int,
        default=20,
        help="Maximum number of fetch-log records to print (default: 20)",
    )
    parser.add_argument(
        "--plot",
        nargs="?",
        const="png",
        choices=["png", "html", "both"],
        default=None,
        help="Save a chart: png (default when bare), html, or both",
    )
    parser.add_argument(
        "--plotly-inline",
        action="store_true",
        help="Embed plotly.js in HTML output instead of using the CDN",
    )
    parser.add_argument("--output", choices=["json", "csv"], help="Also save results (json) or the trade ledger (csv)")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    return build_parser().parse_args(argv)


def _selected_symbols(args: argparse.Namespace) -> list[str]:
    symbols = list(args.symbols) if args.symbols else [args.symbol]
    deduped = list(dict.fromkeys(symbols))
    if not deduped:
        raise SystemExit("At least one symbol is required.")
    return deduped


def validate_args(
    args: argparse.Namespace,
    start_ms: int,
    end_ms: int,
    train_end_ms: int | None = None,
) -> None:
    """Validate numeric and range arguments."""
    numeric_args = [args.cash, args.fee, args.slippage, args.allocation, args.fee_stress]
    if not np.isfinite(numeric_args).all():
        raise SystemExit("Cash, fee, slippage, allocation, and fee stress must be finite numbers.")

    if args.fast is not None and args.fast <= 0:
        raise SystemExit("--fast must be greater than zero")
    if args.slow is not None and args.slow <= 0:
        raise SystemExit("--slow must be greater than zero")
    if args.fast is not None and args.slow is not None and args.fast >= args.slow:
        raise SystemExit("--fast must be smaller than --slow")
    if args.warmup_bars is not None and args.warmup_bars < 0:
        raise SystemExit("--warmup-bars must be non-negative")
    if args.cash <= 0:
        raise SystemExit("--cash must be greater than zero")
    if not (0 <= args.fee < 1):
        raise SystemExit("--fee must be between 0 (inclusive) and 1 (exclusive)")
    if not (0 <= args.slippage < 1):
        raise SystemExit("--slippage must be between 0 (inclusive) and 1 (exclusive)")
    if not (0 < args.allocation <= 1):
        raise SystemExit("--allocation must be between 0 (exclusive) and 1 (inclusive)")
    if args.fee_stress <= 0:
        raise SystemExit("--fee-stress must be greater than zero")
    if args.max_retries <= 0:
        raise SystemExit("--max-retries must be greater than zero")
    if args.min_trades < 0:
        raise SystemExit("--min-trades must be non-negative")
    if args.top <= 0:
        raise SystemExit("--top must be greater than zero")
    if end_ms <= start_ms:
        raise SystemExit("--end must be after --start")
    if train_end_ms is not None and not (start_ms < train_end_ms < end_ms):
        raise SystemExit("--train-end must be after --start and before --end")
    if args.optimize and train_end_ms is None:
        raise SystemExit("--optimize requires --train-end so the best parameters can be held out.")


def _create_exchange(exchange_id: str) -> ExchangeProtocol:
    """Instantiate a ccxt exchange by id."""
    if exchange_id not in ccxt.exchanges:
        raise SystemExit(f"Unsupported exchange: {exchange_id!r}. See ccxt.exchanges for supported ids.")
    exchange_class = getattr(ccxt, exchange_id)
    return cast(ExchangeProtocol, exchange_class({"enableRateLimit": True}))


def _print_fetch_log(args: argparse.Namespace, db_path: Path) -> None:
    """Open the database and print recent fetch records."""
    conn = get_connection(db_path)
    try:
        records = get_fetch_logs(
            conn,
            exchange=args.exchange,
            symbol=args.symbol,
            timeframe=args.timeframe,
            limit=args.fetch_log_limit,
        )
    finally:
        conn.close()
    print_fetch_logs(records)


def _adopt_legacy_cache(args: argparse.Namespace, db_path: Path) -> None:
    """Relabel quarantined v1 cache rows as the selected exchange."""
    conn = get_connection(db_path)
    try:
        before = count_legacy_candles(conn)
        if before == 0:
            print("No legacy (exchange-blind) candles found in this database.")
            return
        try:
            adopted_candles, adopted_logs = adopt_legacy_cache(conn, args.exchange)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        remaining = count_legacy_candles(conn)
    finally:
        conn.close()

    print(
        f"Adopted {adopted_candles} of {before} legacy candle row(s) as {args.exchange!r} "
        f"and relabeled {adopted_logs} fetch-log row(s). "
        f"{remaining} legacy candle row(s) remain."
    )


def _base_params(args: argparse.Namespace) -> dict[str, Any]:
    """Build strategy parameters, mapping legacy --fast/--slow for the MA strategy."""
    params = parse_strategy_params(args.strategy_param)
    strategy_class = get_strategy_class(args.strategy)
    if issubclass(strategy_class, MovingAverageCrossover):
        if args.fast is not None:
            params.setdefault("fast", args.fast)
        if args.slow is not None:
            params.setdefault("slow", args.slow)
    elif args.fast is not None or args.slow is not None:
        raise SystemExit("--fast/--slow only apply to the built-in MA strategy; use --strategy-param instead.")
    return params


def _strategy_from_args(args: argparse.Namespace) -> Strategy:
    return create_strategy(args.strategy, _base_params(args))


def _effective_warmup_bars(strategy: Strategy, grid: dict[str, list[Any]], requested: int | None) -> int:
    """Return enough pre-start history for the base and optimized MA windows.

    Only known moving-average windows contribute grid-derived warmup. Other
    strategy parameters are not assumed to represent bars, so custom strategies
    should expose ``warmup_bars()`` or use ``--warmup-bars`` explicitly.
    """
    values = [max(0, strategy.warmup_bars())]
    if requested is not None:
        values.append(requested)

    if isinstance(strategy, MovingAverageCrossover):
        for name in ("fast", "slow"):
            base_value = strategy.params.get(name)
            candidates = list(grid.get(name, []))
            if base_value is not None:
                candidates.append(base_value)
            for candidate in candidates:
                if isinstance(candidate, bool):
                    continue
                if isinstance(candidate, (int, float)) and np.isfinite(candidate):
                    values.append(max(0, int(np.ceil(candidate))))
    return max(values)


def _validate_symbol(exchange: ExchangeProtocol, symbol: str, timeframe: str) -> None:
    if symbol not in exchange.markets:
        raise SystemExit(f"Symbol {symbol!r} is not supported by {exchange.id}.")
    if exchange.timeframes and timeframe not in exchange.timeframes:
        raise SystemExit(f"Timeframe {timeframe!r} is not supported by {exchange.id}.")


def _window_gaps(
    df: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    step_ms: int,
    timeframe: str,
) -> list[tuple[int, int]]:
    if end_ms <= start_ms:
        return []
    return find_gaps(df, start_ms, end_ms, step_ms, timeframe=timeframe)


def _load_symbols(
    exchange: ExchangeProtocol,
    conn: Any,
    args: argparse.Namespace,
    symbols: Sequence[str],
    start_ms: int,
    end_ms: int,
    fetch_start_ms: int,
    step_ms: int,
    train_end_ms: int | None,
) -> dict[str, LoadedSymbol]:
    loaded: dict[str, LoadedSymbol] = {}
    for symbol in symbols:
        _validate_symbol(exchange, symbol, args.timeframe)
        try:
            fetch_and_cache(
                exchange,
                step_ms,
                conn,
                symbol,
                args.timeframe,
                fetch_start_ms,
                end_ms,
                max_retries=args.max_retries,
                now_ms=args._now_ms,
                force_refresh=args.refresh,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc

        df = load_candles(conn, exchange.id, symbol, args.timeframe, fetch_start_ms, end_ms)
        df = validate_candle_data_integrity(df, skip_invalid=args.skip_invalid_candles)

        warmup_gaps = _window_gaps(df, fetch_start_ms, start_ms, step_ms, args.timeframe)
        eval_gaps = _window_gaps(df, start_ms, end_ms, step_ms, args.timeframe)

        if warmup_gaps:
            warning = (
                f"Initial warmup data for {symbol} has {len(warmup_gaps)} gap(s): "
                f"{_format_gap_preview(warmup_gaps, limit=3)}"
            )
            if args.strict_warmup:
                raise SystemExit(f"ERROR: {warning}\n  Failing because --strict-warmup is enabled.")
            print(f"WARNING: {warning}\n  Indicators may take slightly longer to stabilize accurately.")

        if eval_gaps:
            message = (
                f"{len(eval_gaps)} gap(s) exist in the evaluation window for "
                f"{symbol} {args.timeframe}: {_format_gap_preview(eval_gaps, limit=5)}"
            )
            if not args.allow_gaps:
                raise SystemExit(
                    message
                    + "\nThe exchange may have no candles for part of this range, or a request failed. "
                    "Pass --allow-gaps to proceed anyway."
                )
            print(
                f"WARNING: {message}\n  Proceeding anyway (--allow-gaps set) - "
                "evenly spaced return metrics will be omitted."
            )

        if train_end_ms is not None:
            train_gaps = bool(_window_gaps(df, start_ms, train_end_ms, step_ms, args.timeframe))
            test_gaps = bool(_window_gaps(df, train_end_ms, end_ms, step_ms, args.timeframe))
        else:
            train_gaps = bool(eval_gaps)
            test_gaps = bool(eval_gaps)

        loaded[symbol] = LoadedSymbol(
            symbol=symbol,
            df=df,
            warmup_gaps=bool(warmup_gaps),
            eval_gaps=bool(eval_gaps),
            train_gaps=train_gaps,
            test_gaps=test_gaps,
        )
    return loaded


def _run_window(
    prepared: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    args: argparse.Namespace,
    has_gaps: bool,
    carry_warmup_signal: bool,
    fee_rate: float | None = None,
) -> BacktestResult:
    return run_strategy_window(
        prepared,
        start_ms,
        end_ms,
        starting_cash=args.cash,
        fee_rate=args.fee if fee_rate is None else fee_rate,
        slippage_rate=args.slippage,
        allocation=args.allocation,
        has_gaps=has_gaps,
        carry_warmup_signal=carry_warmup_signal,
    )


def _prepare_until(df: pd.DataFrame, strategy: Strategy, end_ms: int) -> pd.DataFrame:
    """Prepare only the rows before end_ms, keeping earlier rows for warmup."""
    end_dt = pd.Timestamp(end_ms, unit="ms", tz="UTC")
    return prepare_strategy(df.loc[df.index < end_dt].copy(), strategy)


def _evaluate_symbol(
    item: LoadedSymbol,
    prepared: pd.DataFrame,
    args: argparse.Namespace,
    start_ms: int,
    end_ms: int,
    train_end_ms: int | None,
    train_prepared: pd.DataFrame | None = None,
) -> SymbolOutcome:
    stress_fee = args.fee * args.fee_stress
    stress_enabled = args.fee_stress != 1.0

    if train_end_ms is None:
        primary = _run_window(prepared, start_ms, end_ms, args, item.eval_gaps, True)
        stress = (
            _run_window(prepared, start_ms, end_ms, args, item.eval_gaps, True, fee_rate=stress_fee)
            if stress_enabled
            else None
        )
        return SymbolOutcome(
            train=None,
            primary=primary,
            primary_gaps=item.eval_gaps,
            stress=stress,
        )

    if train_prepared is None:
        raise RuntimeError("train_prepared is required when a held-out test window is configured.")

    train = _run_window(train_prepared, start_ms, train_end_ms, args, item.train_gaps, False)
    primary = _run_window(prepared, train_end_ms, end_ms, args, item.test_gaps, False)
    stress = (
        _run_window(prepared, train_end_ms, end_ms, args, item.test_gaps, False, fee_rate=stress_fee)
        if stress_enabled
        else None
    )
    return SymbolOutcome(
        train=train,
        primary=primary,
        primary_gaps=item.test_gaps,
        stress=stress,
    )


def _plot_and_save(
    item: LoadedSymbol,
    outcome: SymbolOutcome,
    args: argparse.Namespace,
    db_path: Path,
    run_stamp: str,
) -> None:
    base = _run_base_name(
        args,
        run_stamp,
        symbol=item.symbol,
        strategy_label=args.strategy_label,
    )
    if args.plot in ("png", "both"):
        save_equity_chart(
            outcome.primary.metrics,
            item.symbol,
            db_path.parent / f"{base}_equity.png",
            trades=outcome.primary.trades,
            df=outcome.primary.df,
        )
    if args.plot in ("html", "both"):
        save_interactive_chart(
            outcome.primary.df,
            outcome.primary.metrics,
            outcome.primary.trades,
            item.symbol,
            db_path.parent / f"{base}_equity.html",
            include_plotlyjs=args.plotly_inline,
        )

    if args.output:
        args.evaluation = "test" if outcome.train is not None else "full"
        save_results(
            outcome.primary.metrics,
            outcome.primary.trades,
            args,
            db_path,
            run_stamp,
            initial_signal=outcome.primary.initial_signal,
            has_warmup_gaps=item.warmup_gaps,
            has_eval_gaps=outcome.primary_gaps,
            effective_end=args._effective_end_label,
            symbol=item.symbol,
            stress_metrics=outcome.stress.metrics if outcome.stress is not None else None,
            train_metrics=outcome.train.metrics if outcome.train is not None else None,
        )


def _print_outcome(
    item: LoadedSymbol,
    outcome: SymbolOutcome,
    args: argparse.Namespace,
    multi: bool,
    optimization_label: str | None = None,
) -> None:
    label = optimization_label or args.strategy_label
    if outcome.train is not None:
        if not multi:
            print_report(
                item.symbol,
                args.timeframe,
                label,
                outcome.train.metrics,
                has_eval_gaps=item.train_gaps,
                has_warmup_gaps=item.warmup_gaps,
                title_suffix=" [train]",
            )
        if not multi:
            print_report(
                item.symbol,
                args.timeframe,
                label,
                outcome.primary.metrics,
                has_eval_gaps=outcome.primary_gaps,
                has_warmup_gaps=item.warmup_gaps,
                title_suffix=" [held-out test]",
            )
    elif not multi:
        print_report(
            item.symbol,
            args.timeframe,
            label,
            outcome.primary.metrics,
            has_eval_gaps=outcome.primary_gaps,
            has_warmup_gaps=item.warmup_gaps,
        )


def _run_fixed(
    loaded: dict[str, LoadedSymbol],
    args: argparse.Namespace,
    start_ms: int,
    end_ms: int,
    train_end_ms: int | None,
    db_path: Path,
    run_stamp: str,
) -> None:
    multi = len(loaded) > 1
    outcomes: dict[str, SymbolOutcome] = {}

    for symbol, item in loaded.items():
        # Instantiate per symbol and per window so stateful custom strategies
        # cannot leak state between independent runs or into the held-out test.
        test_prepared = _prepare_until(
            item.df,
            create_strategy(args.strategy, args.strategy_params),
            end_ms,
        )
        train_prepared = None
        if train_end_ms is not None:
            train_prepared = _prepare_until(
                item.df,
                create_strategy(args.strategy, args.strategy_params),
                train_end_ms,
            )
        outcome = _evaluate_symbol(
            item,
            test_prepared,
            args,
            start_ms,
            end_ms,
            train_end_ms,
            train_prepared,
        )
        outcomes[symbol] = outcome
        _print_outcome(item, outcome, args, multi)
        _plot_and_save(item, outcome, args, db_path, run_stamp)

    if multi:
        if train_end_ms is not None:
            train_metrics = {symbol: outcome.train.metrics for symbol, outcome in outcomes.items() if outcome.train}
            print_multi_summary(train_metrics, title="Train summary")
            print_multi_summary(
                {symbol: outcome.primary.metrics for symbol, outcome in outcomes.items()},
                title="Held-out test summary",
            )
        else:
            print_multi_summary({symbol: outcome.primary.metrics for symbol, outcome in outcomes.items()})

    for symbol, outcome in outcomes.items():
        if outcome.stress is not None:
            print_stress_report(outcome.stress.metrics, args.fee_stress, symbol=symbol)


def _run_optimization(
    loaded: dict[str, LoadedSymbol],
    args: argparse.Namespace,
    grid: dict[str, list[Any]],
    start_ms: int,
    end_ms: int,
    train_end_ms: int,
    db_path: Path,
    run_stamp: str,
) -> None:
    result: OptimizationResult = optimize_strategy(
        frames={symbol: item.df for symbol, item in loaded.items()},
        strategy_spec=args.strategy,
        base_params=_base_params(args),
        grid=grid,
        train_start_ms=start_ms,
        train_end_ms=train_end_ms,
        starting_cash=args.cash,
        fee_rate=args.fee,
        slippage_rate=args.slippage,
        allocation=args.allocation,
        objective=args.objective,
        min_trades=args.min_trades,
        top_n=args.top,
        gap_flags={symbol: item.train_gaps for symbol, item in loaded.items()},
    )
    best = create_strategy(args.strategy, result.best_params)
    args.strategy_params = dict(result.best_params)
    args.strategy_label = best.label()

    multi = len(loaded) > 1
    outcomes: dict[str, SymbolOutcome] = {}
    train_metrics: dict[str, dict[str, Any]] = {}
    test_metrics: dict[str, dict[str, Any]] = {}
    stress_metrics: dict[str, dict[str, Any]] = {}

    for symbol, item in loaded.items():
        # Fresh instances per symbol and per window keep state isolated and
        # prevent the training preparation from seeing held-out data.
        train_prepared = _prepare_until(
            item.df,
            create_strategy(args.strategy, result.best_params),
            train_end_ms,
        )
        test_prepared = _prepare_until(
            item.df,
            create_strategy(args.strategy, result.best_params),
            end_ms,
        )
        outcome = _evaluate_symbol(
            item,
            test_prepared,
            args,
            start_ms,
            end_ms,
            train_end_ms,
            train_prepared,
        )
        outcomes[symbol] = outcome
        if outcome.train is not None:
            train_metrics[symbol] = {
                key: value for key, value in outcome.train.metrics.items() if key != "equity_curve"
            }
        test_metrics[symbol] = {
            key: value for key, value in outcome.primary.metrics.items() if key != "equity_curve"
        }
        if outcome.stress is not None:
            stress_metrics[symbol] = {
                key: value for key, value in outcome.stress.metrics.items() if key != "equity_curve"
            }
        _print_outcome(item, outcome, args, multi, optimization_label=best.label())
        _plot_and_save(item, outcome, args, db_path, run_stamp)

    print_optimization_report(result, train_metrics, test_metrics)
    if multi:
        print_multi_summary(test_metrics, title="Held-out test summary")
    for symbol, outcome in outcomes.items():
        if outcome.stress is not None:
            print_stress_report(outcome.stress.metrics, args.fee_stress, symbol=symbol)

    save_optimization_results(
        result,
        train_metrics,
        test_metrics,
        stress_metrics,
        args,
        db_path,
        run_stamp,
        args.objective,
    )


def _ensure_cwd_on_path() -> None:
    """Make local strategy modules importable without shadowing packages."""
    # Console-script launchers put the Scripts directory on sys.path rather
    # than the working directory. Append the latter so local ``--strategy``
    # modules and their sibling imports resolve as they do with ``python -m``,
    # while installed dependencies such as plotly keep priority.
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.append(cwd)


def main(
    argv: Sequence[str] | None = None,
    exchange_factory: ExchangeFactory | None = None,
    now_ms: int | None = None,
) -> None:
    """Run the downloader and backtest pipeline."""
    _ensure_cwd_on_path()

    args = parse_args(argv)
    args._now_ms = now_ms
    db_path = args.db if args.db else DEFAULT_DB_PATH

    if args.fetch_log:
        if args.fetch_log_limit <= 0:
            raise SystemExit("--fetch-log-limit must be greater than zero")
        _print_fetch_log(args, db_path)
        return

    if args.adopt_legacy_cache:
        _adopt_legacy_cache(args, db_path)
        return

    if args.start is None or args.end is None:
        raise SystemExit("--start and --end are required unless --fetch-log or --adopt-legacy-cache is used.")

    try:
        start_ms = _date_to_ms(args.start)
        requested_end_ms = _date_to_ms(args.end)
        train_end_ms = _date_to_ms(args.train_end) if args.train_end else None
    except (ValueError, OSError, OverflowError) as exc:
        raise SystemExit(f"Could not parse a date as YYYY-MM-DD: {exc}") from exc

    validate_args(args, start_ms, requested_end_ms, train_end_ms)

    strategy = _strategy_from_args(args)
    grid = parse_optimization_grid(args.optimize) if args.optimize else {}
    args.optimization_grid = grid
    warmup_bars = _effective_warmup_bars(strategy, grid, args.warmup_bars)
    args.warmup_bars = warmup_bars
    args.strategy_params = dict(strategy.params)
    args.strategy_label = strategy.label()
    symbols = _selected_symbols(args)

    factory = exchange_factory if exchange_factory is not None else _create_exchange
    exchange = factory(args.exchange)

    try:
        try:
            exchange.load_markets()
        except Exception as exc:
            raise SystemExit(f"Could not load markets from {args.exchange!r}: {exc}") from exc

        for symbol in symbols:
            _validate_symbol(exchange, symbol, args.timeframe)

        try:
            step_ms = int(exchange.parse_timeframe(args.timeframe) * 1000)
        except Exception as exc:
            raise SystemExit(
                f"Unsupported timeframe {args.timeframe!r} for exchange {args.exchange!r}: {exc}"
            ) from exc
        if step_ms <= 0:
            raise SystemExit(f"Invalid timeframe {args.timeframe!r}: step must be positive.")

        effective_now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
        effective_end_ms, was_clamped = resolve_end_ms(
            requested_end_ms,
            args.timeframe,
            step_ms,
            effective_now_ms,
        )
        if was_clamped:
            print(
                f"Note: requested end {args.end} is in the future; "
                f"using the last closed bar close ({_fmt_ts(effective_end_ms)} UTC)."
            )
        if effective_end_ms <= start_ms:
            raise SystemExit("No fully closed candles exist between --start and --end.")
        if train_end_ms is not None and train_end_ms >= effective_end_ms:
            raise SystemExit("--train-end must be before the last fully closed candle.")

        fetch_start_ms = get_warmup_start(start_ms, args.timeframe, step_ms, warmup_bars)
        args._effective_end_label = f"{_fmt_ts(effective_end_ms)} UTC"

        conn = get_connection(db_path)
        try:
            loaded = _load_symbols(
                exchange,
                conn,
                args,
                symbols,
                start_ms,
                effective_end_ms,
                fetch_start_ms,
                step_ms,
                train_end_ms,
            )
        finally:
            conn.close()
    finally:
        try:
            exchange.close()
        except Exception:
            pass

    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    if args.optimize:
        _run_optimization(
            loaded,
            args,
            grid,
            start_ms,
            effective_end_ms,
            train_end_ms if train_end_ms is not None else effective_end_ms,
            db_path,
            run_stamp,
        )
    else:
        _run_fixed(
            loaded,
            args,
            start_ms,
            effective_end_ms,
            train_end_ms,
            db_path,
            run_stamp,
        )
