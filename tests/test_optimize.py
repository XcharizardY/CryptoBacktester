import pandas as pd
import pytest

from crypto_backtester.optimize import (
    optimize,
    optimize_strategy,
    parse_optimization_grid,
)
from crypto_backtester.strategy import Strategy
from tests.helpers import BASE_MS, HOUR_MS, make_rows


def make_frame(count: int = 240) -> pd.DataFrame:
    rows = make_rows(BASE_MS, count)
    index = pd.to_datetime([row[0] for row in rows], unit="ms", utc=True)
    return pd.DataFrame(
        {
            "open": [row[1] for row in rows],
            "high": [row[2] for row in rows],
            "low": [row[3] for row in rows],
            "close": [row[4] for row in rows],
            "volume": [row[5] for row in rows],
        },
        index=index,
    )


class TrainingWindowOnly(Strategy):
    name = "training-window-only"

    def __init__(self, cutoff_ms: int = 0, **params: object) -> None:
        super().__init__(cutoff_ms=cutoff_ms, **params)
        self.cutoff_ms = cutoff_ms

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        cutoff = pd.Timestamp(self.cutoff_ms, unit="ms", tz="UTC")
        if len(df) and df.index[-1] >= cutoff:
            raise RuntimeError("held-out data reached prepare()")
        return df.assign(signal=1)


def test_optimize_public_alias() -> None:
    assert optimize is optimize_strategy


def test_parse_optimization_grid_ranges_and_lists() -> None:
    grid = parse_optimization_grid(["fast=2:4", "slow=4,6", "threshold=0.5:1:0.25"])

    assert grid["fast"] == [2, 3, 4]
    assert grid["slow"] == [4, 6]
    assert grid["threshold"] == [0.5, 0.75, 1.0]


def test_parse_optimization_grid_rejects_bad_input() -> None:
    with pytest.raises(SystemExit, match="name=range"):
        parse_optimization_grid(["fast"])
    with pytest.raises(SystemExit, match="empty name"):
        parse_optimization_grid(["=2"])
    with pytest.raises(SystemExit, match="more than once"):
        parse_optimization_grid(["fast=2:3", "fast=4:5"])
    with pytest.raises(SystemExit, match="step"):
        parse_optimization_grid(["fast=2:3:0"])
    with pytest.raises(SystemExit, match="greater than or equal"):
        parse_optimization_grid(["fast=4:2"])


def test_optimize_strategy_ranks_trials_and_respects_top_n() -> None:
    frame = make_frame()
    start = BASE_MS + 24 * HOUR_MS
    train_end = BASE_MS + 150 * HOUR_MS

    result = optimize_strategy(
        frames={"BTC/USDT": frame},
        strategy_spec="ma",
        base_params={},
        grid={"fast": [2, 3], "slow": [4, 5]},
        train_start_ms=start,
        train_end_ms=train_end,
        starting_cash=10_000.0,
        fee_rate=0.001,
        slippage_rate=0.0005,
        allocation=1.0,
        objective="total_return_pct",
        min_trades=0,
        top_n=2,
    )

    assert result.objective == "total_return_pct"
    assert result.evaluated == 4
    assert result.passed >= 2
    assert len(result.trials) == 2
    assert result.trials[0].score >= result.trials[1].score
    assert result.trials[0].params["fast"] in {2, 3}
    assert "BTC/USDT" in result.trials[0].symbol_scores


def test_optimize_prepares_only_the_training_window() -> None:
    frame = make_frame()
    start = BASE_MS + 24 * HOUR_MS
    train_end = BASE_MS + 150 * HOUR_MS

    result = optimize_strategy(
        frames={"BTC/USDT": frame},
        strategy_spec="tests.test_optimize:TrainingWindowOnly",
        base_params={"cutoff_ms": train_end},
        grid={"window": [2]},
        train_start_ms=start,
        train_end_ms=train_end,
        starting_cash=10_000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
        allocation=1.0,
        objective="total_return_pct",
    )

    assert result.evaluated == 1
    assert result.passed == 1


def test_optimize_rejects_lookahead_instead_of_swallowing_it() -> None:
    frame = make_frame()
    start = BASE_MS + 24 * HOUR_MS
    train_end = BASE_MS + 150 * HOUR_MS

    with pytest.raises(SystemExit, match="look-ahead|future data"):
        optimize_strategy(
            frames={"BTC/USDT": frame},
            strategy_spec="tests.test_strategy:NextBarLookAhead",
            base_params={},
            grid={"dummy": [1]},
            train_start_ms=start,
            train_end_ms=train_end,
            starting_cash=10_000.0,
            fee_rate=0.0,
            slippage_rate=0.0,
            allocation=1.0,
            objective="total_return_pct",
        )


def test_optimize_strategy_uses_median_across_symbols() -> None:
    frame = make_frame()
    start = BASE_MS + 24 * HOUR_MS
    train_end = BASE_MS + 150 * HOUR_MS

    result = optimize_strategy(
        frames={"BTC/USDT": frame, "ETH/USDT": frame},
        strategy_spec="ma",
        base_params={"fast": 2},
        grid={"slow": [4, 5]},
        train_start_ms=start,
        train_end_ms=train_end,
        starting_cash=10_000.0,
        fee_rate=0.001,
        slippage_rate=0.0,
        allocation=1.0,
        objective="cagr_pct",
        min_trades=0,
        top_n=5,
    )

    assert set(result.trials[0].symbol_scores) == {"BTC/USDT", "ETH/USDT"}
    expected = sorted(result.trials[0].symbol_scores.values())[0]
    assert result.trials[0].score >= expected


def test_optimize_strategy_rejects_unknown_objective() -> None:
    with pytest.raises(SystemExit, match="Unknown objective"):
        optimize_strategy(
            frames={"BTC/USDT": make_frame()},
            strategy_spec="ma",
            base_params={},
            grid={"fast": [2], "slow": [4]},
            train_start_ms=BASE_MS,
            train_end_ms=BASE_MS + 10 * HOUR_MS,
            starting_cash=10_000.0,
            fee_rate=0.0,
            slippage_rate=0.0,
            allocation=1.0,
            objective="nope",
        )


def test_optimize_strategy_fails_when_min_trades_filter_removes_all() -> None:
    with pytest.raises(SystemExit, match="No parameter combination"):
        optimize_strategy(
            frames={"BTC/USDT": make_frame()},
            strategy_spec="ma",
            base_params={},
            grid={"fast": [2], "slow": [4]},
            train_start_ms=BASE_MS,
            train_end_ms=BASE_MS + 10 * HOUR_MS,
            starting_cash=10_000.0,
            fee_rate=0.0,
            slippage_rate=0.0,
            allocation=1.0,
            objective="total_return_pct",
            min_trades=100,
        )


def test_optimize_strategy_requires_frames() -> None:
    with pytest.raises(SystemExit, match="No symbols"):
        optimize_strategy(
            frames={},
            strategy_spec="ma",
            base_params={},
            grid={"fast": [2]},
            train_start_ms=BASE_MS,
            train_end_ms=BASE_MS + 10 * HOUR_MS,
            starting_cash=10_000.0,
            fee_rate=0.0,
            slippage_rate=0.0,
            allocation=1.0,
            objective="total_return_pct",
        )
