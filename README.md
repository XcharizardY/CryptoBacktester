# CryptoBacktester

Downloads historical OHLCV ("candlestick") data from any ccxt-supported exchange, caches it in a local SQLite database, and backtests vectorized long-only strategies against it. It includes realistic execution (signals fill at the next bar open, with fees and slippage), exchange-aware caching, held-out optimization, fee stress testing, extended risk metrics, and both PNG and interactive charts.

The built-in strategy is a fast/slow moving-average crossover, but the same engine runs any `Strategy` subclass.

## Requirements

- Python 3.11+
- A ccxt-supported exchange

Install the pinned runtime dependencies:

```bash
pip install -r requirements.txt
```

Or install the package itself, which also provides the `crypto-backtester` command:

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[plot]"       # interactive HTML charts
pip install -e ".[compat]"     # backtesting.py parity checks
pip install -e ".[bench]"      # backtesting.py / vectorbt / backtrader comparisons
```

## Quick start

```bash
python -m crypto_backtester --symbol BTC/USDT --timeframe 1h \
    --start 2023-01-01 --end 2024-01-01 --fast 20 --slow 50 --cash 10000
```

After installation the console script is equivalent:

```bash
crypto-backtester --symbol BTC/USDT --timeframe 1h \
    --start 2023-01-01 --end 2024-01-01
```

The old `python "Historical Backtesting Engine.py" ...` command still works through a small compatibility shim, but is deprecated.

Run several symbols independently and print a comparison summary:

```bash
python -m crypto_backtester --symbols BTC/USDT ETH/USDT SOL/USDT \
    --timeframe 1h --start 2023-01-01 --end 2024-01-01 \
    --fast 20 --slow 50
```

## Candle and cache handling

- `--end` is exclusive. A date-only `--end 2024-01-01` includes candles that close by midnight UTC on 1 January.
- If `--end` is in the future, it is clamped to the last **closed** bar and a note is printed. Still-forming candles are never written to the cache.
- The cache is scoped by **exchange, symbol, timeframe, and timestamp**. Data from Binance and Kraken for the same symbol never overwrite one another.
- Cache writes are UPSERTs, so re-fetching a provisional bar corrects its OHLCV values.
- When a request reaches the live edge, the most recently cached bar is refreshed automatically.
- `--refresh` re-downloads the whole requested range instead of trusting the cache.
- Downloads continue page by page until the range is covered or the exchange returns an empty page, even when an exchange returns fewer candles than the requested limit.
- Only transient failures (network, timeout, rate limit, exchange unavailable/maintenance) are retried with exponential backoff. Bad symbols, bad requests, authentication failures, and unsupported timeframes fail fast.

### Upgrading an exchange-blind cache

Version 1.3 uses schema version 2. Databases created by older releases had no exchange column; their rows cannot be attributed reliably, so migration quarantines them under the exchange name `legacy`. They are visible but not used by normal runs.

Schema upgrades run in one immediate SQLite transaction. A crash during the candle or fetch-log rebuild rolls the whole upgrade back instead of leaving a half-renamed database. If an earlier pre-release already left a `candles_legacy_v1` or `fetch_log_legacy_v1` staging table behind, the next open recovers those rows under `legacy` before continuing.

If you know those rows came from the exchange you are using, adopt them explicitly:

```bash
python -m crypto_backtester --adopt-legacy-cache --exchange binance --db data/market_data.db
```

Existing rows for the target exchange win key conflicts. The old fetch log is relabeled as well.

Inspect the fetch history for the selected exchange, symbol, and timeframe:

```bash
python -m crypto_backtester --fetch-log --exchange binance --symbol BTC/USDT --timeframe 1h
```

## Strategies

The built-in moving-average crossover is selected with `--strategy ma` (the default). `--fast` and `--slow` remain convenient aliases for its parameters:

```bash
python -m crypto_backtester --start 2023-01-01 --end 2024-01-01 \
    --strategy ma --strategy-param fast=10 --strategy-param slow=40
```

A custom strategy is a `module:Class` path or a dotted `module.Class` path. It must subclass `crypto_backtester.strategy.Strategy`, preserve the input index, row count, and OHLCV values, and add a binary `signal` column. At bar N the signal must use only information available through bar N's close; the engine fills it at bar N+1's open.

```python
# my_strategy.py
import pandas as pd

from crypto_backtester.strategy import Strategy


class PriceAboveAverage(Strategy):
    name = "price-above-average"

    def __init__(self, window: int = 50) -> None:
        super().__init__(window=window)
        self.window = window

    def warmup_bars(self) -> int:
        return self.window

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        average = df["close"].rolling(self.window).mean()
        df["signal"] = (df["close"] > average).astype(int)
        return df
```

```bash
python -m crypto_backtester --start 2023-01-01 --end 2024-01-01 \
    --strategy my_strategy:PriceAboveAverage --strategy-param window=50
```

Custom strategy modules are resolved from the current working directory as a fallback after normal Python import paths, so the installed `crypto-backtester` command can load a strategy file from the project you run it in without letting a local file shadow installed packages such as `plotly`. `prepare()` runs over the loaded frame, including warmup bars. `--warmup-bars` can increase the number of pre-start bars fetched and used for indicator warmup; it never goes below the strategy's own requirement.

`prepare()` must be causal. The engine reruns it on shorter prefixes of the same frame and rejects the strategy if any overlapping signal changes when future rows are removed. That catches next-bar peeks, full-sample z-scores or ranks, centered windows, `bfill`, and signals that depend on the frame's length or final row. A causal expanding-window indicator passes. The audit is a practical consistency check, not a sandbox against deliberately evasive code.

## Optimization and held-out testing

`--optimize NAME=RANGE` grid-searches strategy parameters. A range is `start:stop[:step]` and is inclusive of values up to `stop`; a comma-separated list is also accepted. Optimization requires `--train-end` so the best parameters are evaluated on data they never saw.

```bash
python -m crypto_backtester --symbols BTC/USDT ETH/USDT SOL/USDT \
    --timeframe 1h --start 2022-01-01 --train-end 2024-01-01 --end 2025-01-01 \
    --optimize fast=5:40:5 --optimize slow=20:200:20 \
    --objective sqn --min-trades 10 --top 10 --output json
```

- Only the training window is searched. Each symbol is prepared using only rows before `train-end`, so held-out data never reaches `prepare()` during optimization.
- The held-out period `[train-end, end)` is prepared separately and starts flat; training and test metrics never share a prepared frame. A look-ahead strategy is rejected instead of being scored.
- With multiple symbols the ranking score is the **median** of each symbol's objective, and a trial must satisfy `--min-trades` on every symbol.
- The default objective is `sqn`. Available objectives: `sqn`, `calmar_ratio`, `sharpe_ratio`, `sortino_ratio`, `cagr_pct`, `total_return_pct`, `profit_factor`, and `expectancy_pct`.
- Non-finite objectives, trials with too few trades, and invalid parameter combinations are discarded.
- The `--fee-stress` run (default `2.0`, i.e. twice the requested fee) is applied to the held-out test, or to the full run when no split is used. Use `--fee-stress 1` to disable it.

A `--train-end` without `--optimize` still performs a held-out evaluation: the same strategy is reported on the training window and then re-run flat on the test window.

## Metrics

Each report includes:

- Returns: final equity, strategy return, net buy-and-hold return with the same allocation, outperformance, CAGR, and Calmar ratio.
- Risk: annualized volatility, Sharpe, Sortino, alpha and beta versus the same-allocation buy-and-hold benchmark, maximum and average drawdown, and longest/average time underwater.
- Activity: time in market (bars actually holding a position), number of trades, wins/losses, win rate, profit factor, payoff ratio, Kelly fraction, expectancy per trade, SQN, average/median trade duration, best/worst trade, total fees, and estimated slippage.

Sharpe and Sortino assume a 0% risk-free rate and evenly spaced bars. When `--allow-gaps` is used and gaps exist, evenly spaced-bar metrics (volatility, Sharpe, Sortino, alpha/beta, underwater-day estimates) are omitted, but CAGR, Calmar, drawdown, and trade statistics remain available because they use actual timestamps.

## Data gaps and invalid candles

Gap detection extrapolates the exchange's candle grid backward and forward from the cached timestamps, using calendar-aware steps for monthly candles and a fixed seven-day grid for weekly candles. Missing evaluation candles stop the run unless `--allow-gaps` is passed.

`--skip-invalid-candles` drops malformed rows (non-finite values, `high < low`, open/close outside the high/low range, non-positive prices, or negative volume) and repairs duplicate/unsorted timestamps. Dropping rows creates gaps, so the normal gap validation still applies; combine it with `--allow-gaps` when the missing bars are acceptable. `--strict-warmup` aborts if warmup data contains gaps (by default a warning is printed).

## Charts and exported results

```bash
# PNG is the default when --plot is given without a value
python -m crypto_backtester --start 2023-01-01 --end 2024-01-01 --plot

# HTML requires the [plot] extra; embed plotly.js for offline viewing
python -m crypto_backtester --start 2023-01-01 --end 2024-01-01 \
    --plot html --plotly-inline

# Both formats, plus a JSON metrics/trade export
python -m crypto_backtester --start 2023-01-01 --end 2024-01-01 \
    --plot both --output json
```

The SQLite database and generated artifacts are written next to `--db` (by default `data/` in the current working directory):

- `market_data.db` - cached candles, schema version, and fetch history.
- `*_equity.png` - optional static strategy-versus-benchmark chart.
- `*_equity.html` - optional interactive candlestick/trade/equity chart.
- `*_results.json` - config, train/test/stress metrics, and trades.
- `*_trades.csv` - trade ledger.
- `optimization_*_results.json` / `optimization_*_trials.csv` - optimization trials and held-out metrics.

`data/`, database files, and generated artifacts are ignored by git.

## Command-line arguments

| Argument | Description |
|---|---|
| `--symbol` | Trading pair, e.g. `BTC/USDT` (default: `BTC/USDT`). |
| `--symbols` | Space-separated list of symbols to run independently. |
| `--timeframe` | Candle size, e.g. `1m`, `15m`, `1h`, `4h`, `1d`, `1w`, `1M` (default: `1h`). |
| `--start` | Start date, `YYYY-MM-DD` (required unless `--fetch-log` or `--adopt-legacy-cache`). |
| `--end` | End date, `YYYY-MM-DD`, exclusive (required unless `--fetch-log` or `--adopt-legacy-cache`). |
| `--train-end` | Split date for training and held-out evaluation. |
| `--fast` / `--slow` | MA windows; aliases for MA strategy parameters. |
| `--strategy` | `ma` or a custom `module:Class` strategy (default: `ma`). |
| `--strategy-param` | `KEY=VALUE` strategy parameter; repeat as needed. |
| `--optimize` | `NAME=RANGE` grid-search range; repeat as needed. Requires `--train-end`. |
| `--objective` | Optimization objective (default: `sqn`). |
| `--min-trades` | Minimum trades per symbol per optimization trial. |
| `--top` | Number of best trials to print/save (default: 10). |
| `--warmup-bars` | Minimum pre-start candles fetched for indicator warmup; the strategy's own requirement still wins. |
| `--cash` | Starting cash (default: 10000.0). |
| `--fee` | Fee per fill as a fraction (default: 0.001 = 0.1%). |
| `--slippage` | Slippage per fill as a fraction (default: 0.0005). |
| `--allocation` | Fraction of cash committed per trade, `(0, 1]` (default: 1.0). Also used for buy-and-hold. |
| `--fee-stress` | Fee multiplier for the stress run; `1` disables it (default: 2.0). |
| `--exchange` | ccxt exchange id (default: `binance`). |
| `--db` | Path to the SQLite database (default: `data/market_data.db`). |
| `--max-retries` | Retries for transient exchange requests (default: 3). |
| `--allow-gaps` | Proceed when evaluation data has missing bars; uniformly spaced metrics are omitted. |
| `--strict-warmup` | Fail if warmup data contains gaps. |
| `--skip-invalid-candles` | Drop malformed rows instead of aborting. |
| `--refresh` | Re-download the requested range instead of using the cache. |
| `--adopt-legacy-cache` | Relabel exchange-blind v1 rows as `--exchange` and exit. |
| `--fetch-log` | Print recent fetch records and exit. |
| `--fetch-log-limit` | Maximum fetch records to print (default: 20). |
| `--plot` | `png` (default when bare), `html`, or `both`. |
| `--plotly-inline` | Embed plotly.js in HTML output instead of using the CDN. |
| `--output` | Save results as `json`, or the trade ledger as `csv`. |

## Compatibility with backtesting.py

`tests/compat/test_backtesting_py.py` compares trade timing, fill prices, bars held, and per-trade returns against pinned `backtesting.py==0.6.6` using the same signal series. The compatibility CI job is non-blocking because upstream releases can change internal behavior.

Known, intentional differences:

- **Final trade close:** this engine always closes an open position at the last bar's close. With `finalize_trades=True`, backtesting.py closes the final position at the last bar's **open**, so the final trade's exit price and return differ. All earlier trades are compared.
- **Sizing:** backtesting.py's default all-in order rounds to whole units, so its compounded equity and per-trade cash PnL drift from a fractional-allocation engine. The parity test compares per-trade percentage returns (which cancel size) rather than total PnL.
- **Annualization:** CAGR here is geometric over actual elapsed calendar time and remains defined when gaps are allowed. backtesting.py annualizes from bar count/daily returns and omits some statistics when the data are not evenly spaced.
- **Exposure:** "time in market" counts bars where a position is actually held here, based on fills, rather than counting signal bars.

## Development

Install the development tools and run the checks:

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m mypy crypto_backtester
python -m ruff check .
```

The main test suite uses fake exchanges and temporary databases, so it does not require network access. CI runs on Linux and Windows for Python 3.11-3.14. PNG tests run everywhere; HTML tests run when plotly is installed.

Run the optional parity and speed checks:

```bash
pip install -r requirements-compat.txt
python -m pytest tests/compat

pip install -r requirements-bench.txt
python benchmarks/benchmark_500k.py
```

The benchmark prints wall-clock time, bars/second, relative speed, and trade counts for this engine plus any installed reference engines. It uses deterministic synthetic data and does not hit an exchange. The backtest loop operates on NumPy arrays; a 500,000-bar synthetic run takes roughly one second on a typical development machine.

One indicative run (Python 3.14.6, Windows, 50,000 synthetic 1h bars) produced:

| Engine | Time | Trades |
|---|---:|---:|
| crypto_backtester | 0.118s | 532 |
| backtesting.py 0.6.6 | 6.588s | 532 |
| vectorbt 1.2.2 | 0.079s | 532 |
| Backtrader 1.9.78.123 | 14.155s | 531 |

This is a speed comparison, not an accounting-parity test. The crypto_backtester timing includes strategy preparation, the look-ahead audit, and signal generation, while the reference engines receive precomputed signals. Backtrader leaves the final open position open in this harness, which explains its one-trade difference. Timings depend heavily on the machine, Python version, and installed wheels (especially numba's one-time JIT compilation for vectorbt, which the benchmark warms up before timing).

## License

MIT. See [LICENSE](LICENSE).
