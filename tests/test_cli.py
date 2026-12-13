import json
import sqlite3
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path

import pytest

from crypto_backtester.cli import _ensure_cwd_on_path, main, parse_args
from crypto_backtester.constants import _date_to_ms
from crypto_backtester.db import get_connection, log_fetch
from tests.helpers import BASE_MS, HOUR_MS, CliFakeExchange, make_rows


def _create_v1_database(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE candles (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE fetch_log (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                fetched_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("BTC/USDT", "1h", BASE_MS, 100.0, 101.0, 99.0, 100.5, 1.0),
        )
        conn.commit()
    finally:
        conn.close()


def test_main_clamps_future_end_and_records_effective_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.db"
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 5)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 1, 12, 30, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--symbol",
            "BTC/USDT",
            "--timeframe",
            "1h",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-02",
            "--fast",
            "2",
            "--slow",
            "3",
            "--fee",
            "0",
            "--slippage",
            "0",
            "--db",
            str(db_path),
            "--output",
            "json",
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "requested end 2024-01-02 is in the future" in output
    assert "last closed bar close (2024-01-01 12:00 UTC)" in output

    connection = get_connection(db_path)
    try:
        max_ts = connection.execute("SELECT MAX(timestamp) FROM candles").fetchone()[0]
    finally:
        connection.close()
    assert max_ts == int(datetime(2024, 1, 1, 11, 0, tzinfo=UTC).timestamp() * 1000)

    result_files = list(tmp_path.glob("*_results.json"))
    assert len(result_files) == 1
    payload = json.loads(result_files[0].read_text(encoding="utf-8"))
    assert payload["config"]["end"] == "2024-01-02"
    assert payload["config"]["effective_end"] == "2024-01-01 12:00 UTC"
    assert payload["config"]["refresh"] is False
    assert payload["config"]["strategy_params"]["fast"] == 2
    assert "stress_test" in payload["config"]


def test_monthly_cli_does_not_report_false_gaps(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def month_start(year: int, month: int) -> int:
        return int(datetime(year, month, 1, tzinfo=UTC).timestamp() * 1000)

    rows: list[list[float]] = []
    year, month = 2023, 10
    for i in range(9):
        timestamp = month_start(year, month)
        price = 100.0 + i
        rows.append([float(timestamp), price, price + 1, price - 1, price + 0.5, 1.0])
        month = 1 if month == 12 else month + 1
        year = year + 1 if month == 1 else year

    exchange = CliFakeExchange(rows, page_size=100)
    now_ms = int(datetime(2024, 4, 15, 12, 0, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--symbol",
            "BTC/USDT",
            "--timeframe",
            "1M",
            "--start",
            "2024-01-01",
            "--end",
            "2024-06-01",
            "--fast",
            "2",
            "--slow",
            "3",
            "--db",
            str(tmp_path / "market.db"),
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "last closed bar close (2024-04-01 00:00 UTC)" in output
    assert "gap(s) exist in the evaluation window" not in output


def test_fetch_log_mode_prints_records(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.db"
    connection = get_connection(db_path)
    try:
        log_fetch(connection, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + HOUR_MS)
    finally:
        connection.close()

    main(
        [
            "--fetch-log",
            "--symbol",
            "BTC/USDT",
            "--timeframe",
            "1h",
            "--db",
            str(db_path),
        ]
    )

    output = capsys.readouterr().out
    assert "BTC/USDT" in output
    assert "2024-01-01 00:00" in output
    assert "binance" in output


def test_fetch_log_filters_by_exchange(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.db"
    connection = get_connection(db_path)
    try:
        log_fetch(connection, "binance", "BTC/USDT", "1h", BASE_MS, BASE_MS + HOUR_MS)
        log_fetch(connection, "kraken", "BTC/USDT", "1h", BASE_MS, BASE_MS + HOUR_MS)
    finally:
        connection.close()

    main(["--fetch-log", "--exchange", "kraken", "--db", str(db_path)])

    output = capsys.readouterr().out
    assert "kraken" in output
    assert "binance" not in output


def test_fetch_log_limit_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--fetch-log-limit"):
        main(["--fetch-log", "--fetch-log-limit", "0", "--db", str(tmp_path / "market.db")])


def test_dates_are_required_without_fetch_log() -> None:
    with pytest.raises(SystemExit, match="--start and --end are required"):
        main(["--symbol", "BTC/USDT"])


def test_future_start_has_no_closed_candles(tmp_path: Path) -> None:
    exchange = CliFakeExchange(make_rows(BASE_MS, 48), page_size=100)
    now_ms = BASE_MS

    with pytest.raises(SystemExit, match="No fully closed candles"):
        main(
            [
                "--start",
                "2024-01-01",
                "--end",
                "2024-01-02",
                "--fast",
                "2",
                "--slow",
                "3",
                "--db",
                str(tmp_path / "market.db"),
            ],
            exchange_factory=lambda _: exchange,
            now_ms=now_ms,
        )


def test_parse_args_allows_fetch_log_without_dates() -> None:
    args = parse_args(["--fetch-log"])
    assert args.fetch_log is True
    assert args.start is None
    assert args.end is None
    assert args.fast is None
    assert args.slow is None
    assert args.strategy == "ma"


def test_refresh_flag_is_passed_through_to_saved_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.db"
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 5)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 1, 12, 30, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-02",
            "--fast",
            "2",
            "--slow",
            "3",
            "--db",
            str(db_path),
            "--output",
            "json",
            "--refresh",
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    capsys.readouterr()
    result_files = list(tmp_path.glob("*_results.json"))
    payload = json.loads(result_files[0].read_text(encoding="utf-8"))
    assert payload["config"]["refresh"] is True


def test_skip_invalid_candles_requires_allow_gaps(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.db"
    candles = make_rows(_date_to_ms("2023-12-31"), 24 * 3)
    invalid_index = 24 + 10
    candles[invalid_index][2] = candles[invalid_index][3] - 1.0  # high < low
    exchange = CliFakeExchange(candles, page_size=1000)
    now_ms = int(datetime(2024, 1, 5, tzinfo=UTC).timestamp() * 1000)
    base_args = [
        "--start",
        "2024-01-01",
        "--end",
        "2024-01-02",
        "--fast",
        "2",
        "--slow",
        "3",
        "--db",
        str(db_path),
        "--skip-invalid-candles",
    ]

    with pytest.raises(SystemExit, match="gap\\(s\\) exist"):
        main(base_args, exchange_factory=lambda _: exchange, now_ms=now_ms)

    capsys.readouterr()
    main(
        base_args + ["--allow-gaps"],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "dropped 1 invalid candle row(s)" in output
    assert "Proceeding anyway" in output


def test_strategy_params_override_fast_and_slow(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 6)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 10, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-05",
            "--fast",
            "2",
            "--slow",
            "4",
            "--strategy-param",
            "fast=3",
            "--strategy-param",
            "slow=5",
            "--db",
            str(tmp_path / "market.db"),
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "MA(3/5) crossover" in output


def test_custom_strategy_module_from_working_directory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module_name = "local_test_strategy"
    strategy_dir = tmp_path / "strategy"
    strategy_dir.mkdir()
    (strategy_dir / f"{module_name}.py").write_text(
        textwrap.dedent(
            """
            import pandas as pd

            from crypto_backtester.strategy import Strategy


            class AlwaysLong(Strategy):
                name = "always-long"

                def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
                    df = df.copy()
                    df["signal"] = 1
                    return df
            """
        ),
        encoding="utf-8",
    )
    sys.modules.pop(module_name, None)
    monkeypatch.chdir(strategy_dir)

    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 6)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 10, tzinfo=UTC).timestamp() * 1000)

    try:
        main(
            [
                "--start",
                "2024-01-01",
                "--end",
                "2024-01-05",
                "--strategy",
                f"{module_name}:AlwaysLong",
                "--db",
                str(tmp_path / "market.db"),
            ],
            exchange_factory=lambda _: exchange,
            now_ms=now_ms,
        )
    finally:
        sys.path[:] = [entry for entry in sys.path if entry != str(strategy_dir)]
        sys.modules.pop(module_name, None)

    output = capsys.readouterr().out
    assert "always-long" in output


def test_cwd_is_appended_to_sys_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", ["scripts"])

    _ensure_cwd_on_path()

    assert sys.path == ["scripts", str(tmp_path)]


def test_cli_rejects_lookahead_strategy(tmp_path: Path) -> None:
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 6)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 10, tzinfo=UTC).timestamp() * 1000)

    with pytest.raises(SystemExit, match="look-ahead|future data"):
        main(
            [
                "--start",
                "2024-01-01",
                "--end",
                "2024-01-05",
                "--strategy",
                "tests.test_strategy:NextBarLookAhead",
                "--db",
                str(tmp_path / "market.db"),
            ],
            exchange_factory=lambda _: exchange,
            now_ms=now_ms,
        )


def test_multi_symbol_run_prints_summary_and_saves_per_symbol(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 6)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 10, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--symbols",
            "BTC/USDT",
            "ETH/USDT",
            "SOL/USDT",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-05",
            "--fast",
            "2",
            "--slow",
            "3",
            "--db",
            str(tmp_path / "market.db"),
            "--output",
            "json",
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "Summary" in output
    assert "BTC/USDT" in output
    assert "ETH/USDT" in output
    assert "SOL/USDT" in output
    assert len(list(tmp_path.glob("*_results.json"))) == 3


def test_train_end_without_optimize_reports_train_and_test(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candles = make_rows(_date_to_ms("2023-12-20"), 24 * 30)
    exchange = CliFakeExchange(candles, page_size=1000)
    now_ms = int(datetime(2024, 1, 20, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--start",
            "2024-01-01",
            "--train-end",
            "2024-01-10",
            "--end",
            "2024-01-15",
            "--fast",
            "2",
            "--slow",
            "4",
            "--db",
            str(tmp_path / "market.db"),
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "[train]" in output
    assert "[held-out test]" in output


def test_optimization_with_held_out_test_writes_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candles = make_rows(_date_to_ms("2023-12-20"), 24 * 30)
    exchange = CliFakeExchange(candles, page_size=1000)
    now_ms = int(datetime(2024, 1, 20, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--start",
            "2024-01-01",
            "--train-end",
            "2024-01-10",
            "--end",
            "2024-01-15",
            "--optimize",
            "fast=2:3",
            "--optimize",
            "slow=4:5",
            "--objective",
            "total_return_pct",
            "--db",
            str(tmp_path / "market.db"),
            "--output",
            "json",
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "Optimization objective" in output
    assert "Best parameters" in output
    assert "2x fee stress test" in output

    files = list(tmp_path.glob("optimization_*_results.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["evaluated"] == 4
    assert payload["passed"] >= 1
    assert payload["best_params"]["fast"] in {2, 3}
    assert payload["best_params"]["slow"] in {4, 5}
    assert "train_metrics" in payload
    assert "test_metrics" in payload
    assert "stress_metrics" in payload


def test_optimize_requires_train_end(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="requires --train-end"):
        main(
            [
                "--start",
                "2024-01-01",
                "--end",
                "2024-01-10",
                "--optimize",
                "fast=2:3",
                "--db",
                str(tmp_path / "market.db"),
            ]
        )


def test_adopt_legacy_cache(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "legacy.db"
    _create_v1_database(db_path)

    main(["--adopt-legacy-cache", "--exchange", "binance", "--db", str(db_path)])

    output = capsys.readouterr().out
    assert "Adopted 1 of 1 legacy candle row(s)" in output

    connection = get_connection(db_path)
    try:
        row = connection.execute("SELECT exchange, close FROM candles").fetchone()
    finally:
        connection.close()
    assert row is not None
    assert row[0] == "binance"
    assert row[1] == 100.5


def test_html_plot_is_written(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("plotly")
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 6)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 10, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-05",
            "--fast",
            "2",
            "--slow",
            "3",
            "--db",
            str(tmp_path / "market.db"),
            "--plot",
            "html",
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    capsys.readouterr()
    html_files = list(tmp_path.glob("*_equity.html"))
    assert len(html_files) == 1
    assert "Plotly" in html_files[0].read_text(encoding="utf-8", errors="ignore")


def test_plot_both_with_inline_html_and_disabled_fee_stress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("plotly")
    candles = make_rows(_date_to_ms("2023-12-30"), 24 * 6)
    exchange = CliFakeExchange(candles, page_size=100)
    now_ms = int(datetime(2024, 1, 10, tzinfo=UTC).timestamp() * 1000)

    main(
        [
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-05",
            "--fast",
            "2",
            "--slow",
            "3",
            "--db",
            str(tmp_path / "market.db"),
            "--plot",
            "both",
            "--plotly-inline",
            "--fee-stress",
            "1",
        ],
        exchange_factory=lambda _: exchange,
        now_ms=now_ms,
    )

    output = capsys.readouterr().out
    assert "2x fee stress test" not in output
    assert len(list(tmp_path.glob("*_equity.png"))) == 1
    html_files = list(tmp_path.glob("*_equity.html"))
    assert len(html_files) == 1
    assert "plotly.js" in html_files[0].read_text(encoding="utf-8", errors="ignore").lower()
