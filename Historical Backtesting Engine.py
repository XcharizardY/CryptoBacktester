"""Historical crypto market data downloader and moving-average backtester.

Downloads OHLCV candles from a ccxt exchange, caches them in SQLite, checks
for missing bars, and backtests a long-only moving-average crossover strategy
with fees and slippage. See README.md for setup and usage.
"""

import argparse
import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import ccxt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths, constants & helpers
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "market_data.db"

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
FETCH_LIMIT = 1000
SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60
SECONDS_PER_DAY = 24 * 60 * 60
INVALID_FILENAME_CHARS = '<>:"/\\|?*'


def _fmt_ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _date_to_ms(value: str) -> int:
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _safe_filename(value: str) -> str:
    """Replace characters that are invalid in Windows/POSIX file names."""
    return "".join("-" if char in INVALID_FILENAME_CHARS or ord(char) < 32 else char for char in value)


def _run_base_name(args: argparse.Namespace, run_stamp: str) -> str:
    symbol = _safe_filename(args.symbol)
    timeframe = _safe_filename(args.timeframe)
    return f"{symbol}_{timeframe}_ma{args.fast}-{args.slow}_{run_stamp}"


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def get_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candles (
            symbol    TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            open      REAL NOT NULL,
            high      REAL NOT NULL,
            low       REAL NOT NULL,
            close     REAL NOT NULL,
            volume    REAL NOT NULL,
            PRIMARY KEY (symbol, timeframe, timestamp)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fetch_log (
            symbol     TEXT NOT NULL,
            timeframe  TEXT NOT NULL,
            start_ms   INTEGER NOT NULL,
            end_ms     INTEGER NOT NULL,
            fetched_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_candles(
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    rows: Iterable[Sequence[float]],
) -> int:
    """Insert candles, ignoring duplicates, and return the number actually added."""
    before = conn.total_changes
    conn.executemany(
        """
        INSERT OR IGNORE INTO candles
            (symbol, timeframe, timestamp, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [(symbol, timeframe, *row) for row in rows],
    )
    conn.commit()
    return conn.total_changes - before


def log_fetch(
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> None:
    conn.execute(
        "INSERT INTO fetch_log (symbol, timeframe, start_ms, end_ms, fetched_at) VALUES (?, ?, ?, ?, ?)",
        (symbol, timeframe, start_ms, end_ms, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()


def _cached_timestamps(
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> list[int]:
    rows = conn.execute(
        """
        SELECT timestamp
        FROM candles
        WHERE symbol = ? AND timeframe = ? AND timestamp >= ? AND timestamp < ?
        ORDER BY timestamp ASC
        """,
        (symbol, timeframe, start_ms, end_ms),
    ).fetchall()
    return [row[0] for row in rows]


def _missing_ranges(
    existing_ts: Sequence[int],
    start_ms: int,
    end_ms: int,
    step_ms: int,
) -> list[tuple[int, int]]:
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")

    if not existing_ts:
        return [(start_ms, end_ms)]

    gaps: list[tuple[int, int]] = []

    # Extrapolate the grid backwards to find the first expected candle >= start_ms.
    aligned_start = existing_ts[0]
    if aligned_start > start_ms:
        steps = (aligned_start - start_ms) // step_ms
        aligned_start -= steps * step_ms

        if existing_ts[0] > aligned_start:
            gaps.append((aligned_start, existing_ts[0]))

    # Internal gaps.
    for current, following in zip(existing_ts, existing_ts[1:]):
        if following - current > step_ms:
            gaps.append((current + step_ms, following))

    # Extrapolate the grid forwards to find the last expected candle < end_ms.
    aligned_end = existing_ts[-1]
    if end_ms > aligned_end:
        # Subtract 1 because end_ms is a strictly exclusive bound.
        steps = ((end_ms - 1) - aligned_end) // step_ms
        aligned_end += steps * step_ms

        last_expected_next = existing_ts[-1] + step_ms
        if last_expected_next <= aligned_end:
            gaps.append((last_expected_next, min(aligned_end + step_ms, end_ms)))

    return gaps


def find_gaps(
    df: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    step_ms: int,
) -> list[tuple[int, int]]:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex")

    index = df.index.tz_localize("UTC") if df.index.tz is None else df.index
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    existing_ts = ((index - epoch) // pd.Timedelta(milliseconds=1)).astype("int64").tolist()
    existing_ts = [ts for ts in existing_ts if start_ms <= ts < end_ms]
    return _missing_ranges(existing_ts, start_ms, end_ms, step_ms)


def load_candles(
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    df = pd.read_sql_query(
        """
        SELECT timestamp, open, high, low, close, volume
        FROM candles
        WHERE symbol = ? AND timeframe = ? AND timestamp >= ? AND timestamp < ?
        ORDER BY timestamp ASC
        """,
        conn,
        params=(symbol, timeframe, start_ms, end_ms),
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp")


def validate_candle_data_integrity(df: pd.DataFrame) -> None:
    if df.empty:
        raise SystemExit("No candle data available to validate.")
    if df.index.duplicated().any():
        raise SystemExit("Duplicate timestamps found in loaded candles - data integrity issue.")
    if not df.index.is_monotonic_increasing:
        raise SystemExit("Candle data is not sorted by time.")

    columns = list(OHLCV_COLUMNS)
    if df[columns].isnull().any().any():
        raise SystemExit("Candle data contains missing OHLCV values.")
    if not np.isfinite(df[columns].to_numpy()).all():
        raise SystemExit("Candle data contains non-finite (Infinity or NaN) values.")

    if (df["high"] < df["low"]).any():
        raise SystemExit("Candle data contains rows where high < low.")
    if (df["open"] < df["low"]).any() or (df["open"] > df["high"]).any():
        raise SystemExit("Open price falls outside the candle's high/low range.")
    if (df["close"] < df["low"]).any() or (df["close"] > df["high"]).any():
        raise SystemExit("Close price falls outside the candle's high/low range.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise SystemExit("Prices must be positive.")
    if (df["volume"] < 0).any():
        raise SystemExit("Volume cannot be negative.")


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
def fetch_and_cache(
    exchange,
    step_ms: int,
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
    max_retries: int = 3,
) -> None:
    existing_ts = _cached_timestamps(conn, symbol, timeframe, start_ms, end_ms)
    gaps = _missing_ranges(existing_ts, start_ms, end_ms, step_ms)

    if not gaps:
        print(f"Cache already covers {symbol} {timeframe} for the requested range - skipping download.")
        return

    total_saved = 0
    for gap_start, gap_end in gaps:
        print(f"Fetching {symbol} {timeframe} from {exchange.id} ({_fmt_ts(gap_start)} -> {_fmt_ts(gap_end)})...")
        total_saved += _download_range(
            exchange,
            conn,
            symbol,
            timeframe,
            gap_start,
            gap_end,
            step_ms,
            max_retries,
        )

    log_fetch(conn, symbol, timeframe, start_ms, end_ms)
    print(f"Done. {total_saved} new candles cached.")


def _download_range(
    exchange,
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    range_start: int,
    range_end: int,
    step_ms: int,
    max_retries: int,
) -> int:
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")
    if max_retries <= 0:
        raise ValueError("max_retries must be positive")

    cursor = range_start
    saved = 0

    while cursor < range_end:
        batch = None
        for attempt in range(1, max_retries + 1):
            try:
                batch = exchange.fetch_ohlcv(
                    symbol,
                    timeframe=timeframe,
                    since=cursor,
                    limit=FETCH_LIMIT,
                )
                break
            except Exception as exc:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Failed to fetch {symbol} {timeframe} after {max_retries} attempts: {exc}"
                    ) from exc
                wait = 2**attempt
                print(f"  fetch failed ({exc}); retrying in {wait}s...")
                time.sleep(wait)

        if not batch:
            break

        batch = sorted(batch, key=lambda row: row[0])
        raw_last_ts = batch[-1][0]
        filtered = [row for row in batch if range_start <= row[0] < range_end]
        if filtered:
            saved += save_candles(conn, symbol, timeframe, filtered)

        if raw_last_ts <= cursor:
            break
        cursor = raw_last_ts + step_ms

        if len(batch) < FETCH_LIMIT or cursor >= range_end:
            break

    return saved


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
def add_moving_averages(df: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    df = df.copy()
    df["ma_fast"] = df["close"].rolling(fast).mean()
    df["ma_slow"] = df["close"].rolling(slow).mean()
    return df


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["signal"] = (df["ma_fast"] > df["ma_slow"]).astype(int)
    return df


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    pnl: float
    return_pct: float
    fees: float
    estimated_slippage: float
    forced_close: bool

    @property
    def winner(self) -> bool:
        return self.pnl > 0


@dataclass
class _Position:
    entry_time: pd.Timestamp
    entry_price: float
    cash_used: float
    entry_fee: float
    entry_slippage: float


def _close_position(
    position: _Position,
    exit_time: pd.Timestamp,
    reference_price: float,
    holdings: float,
    fee_rate: float,
    slippage_rate: float,
    forced_close: bool,
) -> tuple[Trade, float]:
    exit_price = reference_price * (1 - slippage_rate)
    proceeds = holdings * exit_price
    exit_fee = proceeds * fee_rate
    net_proceeds = proceeds - exit_fee
    pnl = net_proceeds - position.cash_used

    trade = Trade(
        entry_time=position.entry_time,
        entry_price=position.entry_price,
        exit_time=exit_time,
        exit_price=exit_price,
        pnl=pnl,
        return_pct=(pnl / position.cash_used) * 100,
        fees=position.entry_fee + exit_fee,
        estimated_slippage=position.entry_slippage + holdings * reference_price * slippage_rate,
        forced_close=forced_close,
    )
    return trade, net_proceeds


def compute_buy_hold_equity(
    df: pd.DataFrame,
    starting_cash: float,
    fee_rate: float,
    slippage_rate: float,
) -> pd.Series:
    entry_price = df["open"].iloc[0] * (1 + slippage_rate)
    entry_fee = starting_cash * fee_rate
    holdings = (starting_cash - entry_fee) / entry_price

    equity = holdings * df["close"]

    exit_price = df["close"].iloc[-1] * (1 - slippage_rate)
    exit_proceeds = holdings * exit_price
    exit_fee = exit_proceeds * fee_rate
    equity.iloc[-1] = exit_proceeds - exit_fee
    return equity


def run_backtest(
    df: pd.DataFrame,
    starting_cash: float,
    fee_rate: float,
    slippage_rate: float,
    allocation: float,
    initial_signal: bool = False,
) -> tuple[pd.DataFrame, list[Trade]]:
    df = df.copy()
    n = len(df)

    cash = starting_cash
    holdings = 0.0
    position: Optional[_Position] = None
    equity_curve = [starting_cash] * n
    trades: list[Trade] = []

    for i in range(n):
        timestamp = df.index[i]
        open_price = df["open"].iloc[i]
        want_in_position = initial_signal if i == 0 else bool(df["signal"].iloc[i - 1])

        if want_in_position and position is None:
            buy_price = open_price * (1 + slippage_rate)
            spend = cash * allocation
            fee_cost = spend * fee_rate
            holdings = (spend - fee_cost) / buy_price
            cash -= spend
            position = _Position(
                entry_time=timestamp,
                entry_price=buy_price,
                cash_used=spend,
                entry_fee=fee_cost,
                entry_slippage=holdings * open_price * slippage_rate,
            )

        elif not want_in_position and position is not None:
            trade, net_proceeds = _close_position(
                position,
                exit_time=timestamp,
                reference_price=open_price,
                holdings=holdings,
                fee_rate=fee_rate,
                slippage_rate=slippage_rate,
                forced_close=False,
            )
            cash += net_proceeds
            trades.append(trade)
            holdings = 0.0
            position = None

        equity_curve[i] = cash + holdings * df["close"].iloc[i]

    if position is not None:
        trade, net_proceeds = _close_position(
            position,
            exit_time=df.index[-1],
            reference_price=df["close"].iloc[-1],
            holdings=holdings,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
            forced_close=True,
        )
        cash += net_proceeds
        trades.append(trade)
        equity_curve[-1] = cash

    df["equity"] = equity_curve
    df["buy_hold_equity"] = compute_buy_hold_equity(df, starting_cash, fee_rate, slippage_rate)
    return df, trades


def compute_metrics(
    df: pd.DataFrame,
    trades: Sequence[Trade],
    starting_cash: float,
    avg_bar_seconds: float,
    has_gaps: bool = False,
    initial_signal: bool = False,
) -> dict[str, Any]:
    final_equity = float(df["equity"].iloc[-1])
    buy_hold_final = float(df["buy_hold_equity"].iloc[-1])
    total_return_pct = (final_equity / starting_cash - 1) * 100
    buy_hold_return_pct = (buy_hold_final / starting_cash - 1) * 100

    bar_returns = df["equity"].pct_change().fillna(0)
    bars_per_year = SECONDS_PER_YEAR / avg_bar_seconds if avg_bar_seconds > 0 else float("nan")

    elapsed_seconds = (df.index[-1] - df.index[0]).total_seconds()
    years = elapsed_seconds / SECONDS_PER_YEAR if elapsed_seconds > 0 else float("nan")

    running_max = df["equity"].cummax()
    drawdown = (df["equity"] - running_max) / running_max
    max_drawdown_pct = float(drawdown.min() * 100)

    max_dd_streak = streak = 0
    for is_down in drawdown < 0:
        streak = streak + 1 if is_down else 0
        max_dd_streak = max(max_dd_streak, streak)

    if has_gaps:
        cagr_pct = float("nan")
        vol_annual_pct = float("nan")
        sharpe = float("nan")
        sortino = float("nan")
        longest_underwater_days = float("nan")
    else:
        cagr_pct = ((final_equity / starting_cash) ** (1 / years) - 1) * 100 if years and years > 0 else float("nan")

        returns_std = bar_returns.std()
        vol_annual_pct = returns_std * np.sqrt(bars_per_year) * 100 if np.isfinite(bars_per_year) else float("nan")

        downside = bar_returns[bar_returns < 0]
        downside_std = downside.std() if len(downside) else 0.0
        sharpe = (
            bar_returns.mean() / returns_std * np.sqrt(bars_per_year)
            if returns_std and np.isfinite(bars_per_year)
            else float("nan")
        )
        sortino = (
            bar_returns.mean() / downside_std * np.sqrt(bars_per_year)
            if downside_std and np.isfinite(bars_per_year)
            else float("nan")
        )
        longest_underwater_days = (
            max_dd_streak * avg_bar_seconds / SECONDS_PER_DAY if avg_bar_seconds > 0 else float("nan")
        )

    position_series = df["signal"].shift(1).fillna(int(initial_signal))
    time_in_market_pct = float(position_series.mean() * 100)

    num_trades = len(trades)
    wins = [trade for trade in trades if trade.winner]
    win_rate_pct = (len(wins) / num_trades * 100) if num_trades else 0.0

    gross_profit = sum(trade.pnl for trade in trades if trade.pnl > 0)
    gross_loss = abs(sum(trade.pnl for trade in trades if trade.pnl < 0))
    if gross_loss:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else float("nan")

    best_trade = max(trades, key=lambda trade: trade.return_pct) if trades else None
    worst_trade = min(trades, key=lambda trade: trade.return_pct) if trades else None

    return {
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "buy_hold_final_equity": buy_hold_final,
        "buy_hold_return_pct": buy_hold_return_pct,
        "outperformance_pct": total_return_pct - buy_hold_return_pct,
        "cagr_pct": cagr_pct,
        "annualized_volatility_pct": vol_annual_pct,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_drawdown_pct,
        "longest_underwater_bars": max_dd_streak,
        "longest_underwater_days": longest_underwater_days,
        "time_in_market_pct": time_in_market_pct,
        "num_trades": num_trades,
        "win_rate_pct": win_rate_pct,
        "profit_factor": profit_factor,
        "best_trade_pct": best_trade.return_pct if best_trade else None,
        "worst_trade_pct": worst_trade.return_pct if worst_trade else None,
        "total_fees": sum(trade.fees for trade in trades),
        "total_slippage": sum(trade.estimated_slippage for trade in trades),
        "equity_curve": df[["equity", "buy_hold_equity"]],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _fmt(value: Any, suffix: str = "", decimals: int = 2) -> str:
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
    preview = ", ".join(f"{_fmt_ts(start)} -> {_fmt_ts(end)}" for start, end in gaps[:limit])
    if len(gaps) > limit:
        preview += f" (+{len(gaps) - limit} more)"
    return preview


def print_report(
    symbol: str,
    timeframe: str,
    fast: int,
    slow: int,
    results: dict[str, Any],
    has_eval_gaps: bool,
    has_warmup_gaps: bool,
) -> None:
    gap_note = " (Omitted due to data gaps)" if has_eval_gaps else ""

    print("\n" + "=" * 60)
    print(f"  {symbol}  ({timeframe}) - MA({fast}) / MA({slow}) crossover")
    print("=" * 60)
    print(f"  Final equity:               ${_fmt(results['final_equity'])}")
    print(f"  Strategy return:            {_fmt(results['total_return_pct'], '%')}")
    print(f"  Buy & hold return (net):    {_fmt(results['buy_hold_return_pct'], '%')}")
    print(f"  Outperformance:             {_fmt(results['outperformance_pct'], '%')}")
    print(f"  CAGR:                       {_fmt(results['cagr_pct'], '%')}{gap_note}")
    print(f"  Annualized volatility:      {_fmt(results['annualized_volatility_pct'], '%')}{gap_note}")
    print(f"  Sharpe ratio:               {_fmt(results['sharpe_ratio'])}{gap_note}")
    print(f"  Sortino ratio:              {_fmt(results['sortino_ratio'])}{gap_note}")
    print(f"  Max drawdown:               {_fmt(results['max_drawdown_pct'], '%')}")
    print(
        f"  Longest time underwater:    {results['longest_underwater_bars']} bars "
        f"(~{_fmt(results['longest_underwater_days'], ' days')}){gap_note}"
    )
    print(f"  Time in market:             {_fmt(results['time_in_market_pct'], '%')}")
    print("-" * 60)
    print(f"  Number of trades:           {results['num_trades']}")
    print(f"  Win rate:                   {_fmt(results['win_rate_pct'], '%')}")
    print(f"  Profit factor:              {_fmt(results['profit_factor'])}")
    print(f"  Best trade:                 {_fmt(results['best_trade_pct'], '%')}")
    print(f"  Worst trade:                {_fmt(results['worst_trade_pct'], '%')}")
    print(f"  Total fees paid:            ${_fmt(results['total_fees'])}")
    print(f"  Est. total slippage:        ${_fmt(results['total_slippage'])}")
    print("-" * 60)

    if has_eval_gaps:
        print("  Time-dependent metrics were omitted because gaps were")
        print("  allowed and present in the evaluation data.")
    else:
        print("  Sharpe/Sortino assume a 0% risk-free rate and evenly spaced")
        print("  bars (checked by the gap validation above).")
        if has_warmup_gaps:
            print("  * Note: Warmup data contained gaps. Initial MAs may be slightly skewed.")

    print("=" * 60 + "\n")


def save_equity_chart(results: dict[str, Any], symbol: str, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = results["equity_curve"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(curve.index, curve["equity"], label="Strategy")
    ax.plot(curve.index, curve["buy_hold_equity"], label="Buy & hold (net of costs)", linestyle="--")
    ax.set_title(f"{symbol} - strategy vs buy & hold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    fig.tight_layout()

    try:
        fig.savefig(out_path)
    finally:
        plt.close(fig)
    print(f"Chart saved -> {out_path}")


def save_results(
    results: dict[str, Any],
    trades: Sequence[Trade],
    args: argparse.Namespace,
    db_path: Path,
    run_stamp: str,
    initial_signal: bool,
    has_warmup_gaps: bool,
    has_eval_gaps: bool,
) -> None:
    out_dir = db_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = _run_base_name(args, run_stamp)

    config = {
        "symbol": args.symbol,
        "timeframe": args.timeframe,
        "start": args.start,
        "end": args.end,
        "fast": args.fast,
        "slow": args.slow,
        "cash": args.cash,
        "fee": args.fee,
        "slippage": args.slippage,
        "allocation": args.allocation,
        "exchange": args.exchange,
        "allow_gaps": args.allow_gaps,
        "strict_warmup": args.strict_warmup,
        "max_retries": args.max_retries,
        "warmup_bars": args.slow,
        "initial_signal": initial_signal,
        "has_warmup_gaps": has_warmup_gaps,
        "has_eval_gaps": has_eval_gaps,
    }

    metrics = {key: value for key, value in results.items() if key != "equity_curve"}
    trade_rows = [asdict(trade) for trade in trades]

    if args.output == "json":
        path = out_dir / f"{base}_results.json"
        payload = _clean_json_floats(
            {
                "config": config,
                "metrics": metrics,
                "trades": trade_rows,
            }
        )
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, default=str)
        print(f"Results saved -> {path}")
    elif args.output == "csv":
        path = out_dir / f"{base}_trades.csv"
        columns = list(Trade.__dataclass_fields__)
        pd.DataFrame(trade_rows, columns=columns).to_csv(path, index=False)
        print(f"Trade ledger saved -> {path}")


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest a moving-average crossover strategy.")
    parser.add_argument("--symbol", default="BTC/USDT", help="Trading pair, e.g. BTC/USDT")
    parser.add_argument("--timeframe", default="1h", help="Candle size, e.g. 1m, 15m, 1h, 4h, 1d")
    parser.add_argument("--start", required=True, help="Start date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date (exclusive), YYYY-MM-DD")
    parser.add_argument("--fast", type=int, default=20, help="Fast moving-average window")
    parser.add_argument("--slow", type=int, default=50, help="Slow moving-average window")
    parser.add_argument("--cash", type=float, default=10_000.0, help="Starting cash")
    parser.add_argument("--fee", type=float, default=0.001, help="Fee per fill, as a fraction (0.001 = 0.1%%)")
    parser.add_argument("--slippage", type=float, default=0.0005, help="Slippage per fill, as a fraction")
    parser.add_argument("--allocation", type=float, default=1.0, help="Fraction of cash committed per trade, (0-1]")
    parser.add_argument("--exchange", default="binance", help="ccxt exchange id")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to the SQLite database (default: data/market_data.db)",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Retries for a failed exchange request")
    parser.add_argument("--allow-gaps", action="store_true", help="Proceed even if the candle data has missing bars")
    parser.add_argument("--strict-warmup", action="store_true", help="Fail if the warmup period contains data gaps")
    parser.add_argument("--plot", action="store_true", help="Save an equity curve chart next to the database")
    parser.add_argument("--output", choices=["json", "csv"], help="Also save results (json) or the trade ledger (csv)")
    return parser.parse_args()


def validate_args(args: argparse.Namespace, start_ms: int, end_ms: int) -> None:
    numeric_args = [args.cash, args.fee, args.slippage, args.allocation]
    if not np.isfinite(numeric_args).all():
        raise SystemExit("Cash, fee, slippage, and allocation must be finite numbers.")

    if args.fast <= 0:
        raise SystemExit("--fast must be greater than zero")
    if args.slow <= 0:
        raise SystemExit("--slow must be greater than zero")
    if args.fast >= args.slow:
        raise SystemExit("--fast must be smaller than --slow")
    if args.cash <= 0:
        raise SystemExit("--cash must be greater than zero")
    if not (0 <= args.fee < 1):
        raise SystemExit("--fee must be between 0 (inclusive) and 1 (exclusive)")
    if not (0 <= args.slippage < 1):
        raise SystemExit("--slippage must be between 0 (inclusive) and 1 (exclusive)")
    if not (0 < args.allocation <= 1):
        raise SystemExit("--allocation must be between 0 (exclusive) and 1 (inclusive)")
    if args.max_retries <= 0:
        raise SystemExit("--max-retries must be greater than zero")
    if end_ms <= start_ms:
        raise SystemExit("--end must be after --start")


def main() -> None:
    args = parse_args()

    try:
        start_ms = _date_to_ms(args.start)
        end_ms = _date_to_ms(args.end)
    except (ValueError, OSError, OverflowError) as exc:
        raise SystemExit(f"Could not parse --start/--end as YYYY-MM-DD: {exc}") from exc

    validate_args(args, start_ms, end_ms)
    db_path = args.db if args.db else DEFAULT_DB_PATH

    if args.exchange not in ccxt.exchanges:
        raise SystemExit(f"Unsupported exchange: {args.exchange!r}. See ccxt.exchanges for supported ids.")

    exchange_class = getattr(ccxt, args.exchange)
    exchange = exchange_class({"enableRateLimit": True})

    try:
        try:
            exchange.load_markets()
        except Exception as exc:
            raise SystemExit(f"Could not load markets from {args.exchange!r}: {exc}") from exc

        if args.symbol not in exchange.markets:
            raise SystemExit(f"Symbol {args.symbol!r} is not supported by {args.exchange}.")

        if exchange.timeframes and args.timeframe not in exchange.timeframes:
            raise SystemExit(f"Timeframe {args.timeframe!r} is not supported by {args.exchange}.")

        try:
            step_ms = int(exchange.parse_timeframe(args.timeframe) * 1000)
        except Exception as exc:
            raise SystemExit(f"Unsupported timeframe {args.timeframe!r} for exchange {args.exchange!r}: {exc}") from exc

        if step_ms <= 0:
            raise SystemExit(f"Invalid timeframe {args.timeframe!r}: step must be positive.")

        fetch_start_ms = start_ms - args.slow * step_ms

        conn = get_connection(db_path)
        try:
            fetch_and_cache(
                exchange,
                step_ms,
                conn,
                args.symbol,
                args.timeframe,
                fetch_start_ms,
                end_ms,
                max_retries=args.max_retries,
            )
            df = load_candles(conn, args.symbol, args.timeframe, fetch_start_ms, end_ms)
        finally:
            conn.close()
    finally:
        try:
            exchange.close()
        except Exception:
            pass

    # Basic OHLCV sanity validation (NaNs, sorting, open/high/low/close structure).
    validate_candle_data_integrity(df)

    # Gap processing explicitly separated by window.
    warmup_gaps = find_gaps(df, fetch_start_ms, start_ms, step_ms)
    eval_gaps = find_gaps(df, start_ms, end_ms, step_ms)

    has_warmup_gaps = bool(warmup_gaps)
    has_eval_gaps = bool(eval_gaps)

    if has_warmup_gaps:
        warning = f"Initial warmup data has {len(warmup_gaps)} gap(s): {_format_gap_preview(warmup_gaps, limit=3)}"
        if args.strict_warmup:
            raise SystemExit(f"ERROR: {warning}\n  Failing because --strict-warmup is enabled.")
        print(f"WARNING: {warning}\n  Moving averages may take slightly longer to stabilize accurately.")

    if has_eval_gaps:
        message = (
            f"{len(eval_gaps)} gap(s) exist in the evaluation window for "
            f"{args.symbol} {args.timeframe}: {_format_gap_preview(eval_gaps, limit=5)}"
        )
        if args.allow_gaps:
            print(
                f"WARNING: {message}\n  Proceeding anyway (--allow-gaps set) - time-dependent metrics will be omitted."
            )
        else:
            raise SystemExit(
                message + "\nThis usually means the exchange doesn't have data that far back, or a "
                "request failed. Pass --allow-gaps to proceed anyway."
            )

    df = add_moving_averages(df, args.fast, args.slow)
    df = generate_signals(df)

    # Capture the boundary signal right before trimming the warmup candles.
    start_dt = pd.to_datetime(start_ms, unit="ms", utc=True)
    warmup_mask = df.index < start_dt
    warmup_signal = bool(df.loc[warmup_mask, "signal"].iloc[-1]) if warmup_mask.any() else False

    # Trim warmup candles so evaluation rigorously matches the requested timeframe.
    df = df.loc[~warmup_mask].copy()

    if len(df) < 2:
        raise SystemExit("Not enough evaluation candles remain to run the backtest.")

    avg_bar_seconds = df.index.to_series().diff().median().total_seconds()
    df_out, trades = run_backtest(
        df,
        starting_cash=args.cash,
        fee_rate=args.fee,
        slippage_rate=args.slippage,
        allocation=args.allocation,
        initial_signal=warmup_signal,
    )

    results = compute_metrics(
        df_out,
        trades,
        args.cash,
        avg_bar_seconds,
        has_gaps=has_eval_gaps,
        initial_signal=warmup_signal,
    )

    print_report(
        args.symbol,
        args.timeframe,
        args.fast,
        args.slow,
        results,
        has_eval_gaps=has_eval_gaps,
        has_warmup_gaps=has_warmup_gaps,
    )

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if args.plot:
        chart_name = f"{_run_base_name(args, run_stamp)}_equity.png"
        save_equity_chart(results, args.symbol, db_path.parent / chart_name)

    if args.output:
        save_results(
            results,
            trades,
            args,
            db_path,
            run_stamp,
            initial_signal=warmup_signal,
            has_warmup_gaps=has_warmup_gaps,
            has_eval_gaps=has_eval_gaps,
        )


if __name__ == "__main__":
    main()
