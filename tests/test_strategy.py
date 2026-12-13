import pandas as pd
import pytest

from crypto_backtester.engine import add_moving_averages, generate_signals
from crypto_backtester.strategy import (
    MovingAverageCrossover,
    Strategy,
    create_strategy,
    get_strategy_class,
    parse_scalar,
    parse_strategy_params,
    prepare_strategy,
)


def make_df(count: int = 12) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=count, freq="h", tz="UTC")
    close = [100.0 + i for i in range(count)]
    return pd.DataFrame(
        {
            "open": close,
            "high": [price + 1 for price in close],
            "low": [price - 1 for price in close],
            "close": close,
            "volume": [1.0] * count,
        },
        index=index,
    )


class IndexChangingStrategy(Strategy):
    name = "bad-index"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.iloc[:-1].assign(signal=1)


class NaNSignalStrategy(Strategy):
    name = "bad-nan"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(signal=[float("nan")] * len(df))


class NonBinaryStrategy(Strategy):
    name = "bad-binary"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(signal=2)


class ConstantStrategy(Strategy):
    name = "constant"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(signal=1)


class NextBarLookAhead(Strategy):
    name = "next-bar-lookahead"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["signal"] = (df["close"].shift(-1) > df["close"]).astype(int)
        return df


class FullSampleZScore(Strategy):
    name = "full-sample-zscore"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        zscore = (df["close"] - df["close"].mean()) / df["close"].std(ddof=0)
        df["signal"] = (zscore > 0).astype(int)
        return df


class CausalExpandingMean(Strategy):
    name = "causal-expanding-mean"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["signal"] = (df["close"] > df["close"].expanding().mean()).astype(int)
        return df


class MutatingPriceStrategy(Strategy):
    name = "mutating-prices"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["close"] = df["close"].shift(-1).fillna(df["close"])
        df["signal"] = 1
        return df


def test_moving_average_crossover_generates_binary_signals() -> None:
    strategy = MovingAverageCrossover(fast=2, slow=4)
    prepared = strategy.prepare(make_df())

    assert strategy.warmup_bars() == 4
    assert strategy.label() == "MA(2/4) crossover"
    assert set(prepared["signal"].unique()).issubset({0, 1})
    assert prepared["signal"].iloc[-1] == 1
    assert prepared["ma_fast"].iloc[-1] > prepared["ma_slow"].iloc[-1]
    assert len(prepared) == len(make_df())


def test_moving_average_crossover_validates_parameters() -> None:
    with pytest.raises(ValueError, match="positive"):
        MovingAverageCrossover(fast=0, slow=4)
    with pytest.raises(ValueError, match="integer"):
        MovingAverageCrossover(fast=2.5, slow=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="smaller"):
        MovingAverageCrossover(fast=4, slow=4)
    with pytest.raises(TypeError, match="Unknown"):
        MovingAverageCrossover(fast=2, slow=4, other=1)


def test_parse_strategy_params_and_scalars() -> None:
    assert parse_scalar("true") is True
    assert parse_scalar("False") is False
    assert parse_scalar("42") == 42
    assert parse_scalar("0.5") == 0.5
    assert parse_scalar("hello") == "hello"
    assert parse_strategy_params(["fast=2", "slow=4", "name=trend"]) == {
        "fast": 2,
        "slow": 4,
        "name": "trend",
    }

    with pytest.raises(SystemExit, match="key=value"):
        parse_strategy_params(["broken"])
    with pytest.raises(SystemExit, match="empty key"):
        parse_strategy_params(["=value"])


def test_strategy_factory_and_registry() -> None:
    strategy = create_strategy("ma", {"fast": 3, "slow": 5})
    assert isinstance(strategy, MovingAverageCrossover)
    assert strategy.fast == 3
    assert strategy.slow == 5
    assert get_strategy_class("moving_average") is MovingAverageCrossover

    with pytest.raises(SystemExit, match="Unknown strategy"):
        get_strategy_class("does-not-exist")
    with pytest.raises(SystemExit, match="Invalid parameters"):
        create_strategy("ma", {"fast": 9, "slow": 2})


def test_get_strategy_class_imports_a_module_path() -> None:
    assert get_strategy_class("tests.test_strategy:ConstantStrategy") is ConstantStrategy


def test_prepare_strategy_accepts_a_valid_custom_strategy() -> None:
    prepared = prepare_strategy(make_df(), ConstantStrategy())
    assert prepared["signal"].tolist() == [1] * len(prepared)


def test_prepare_strategy_accepts_causal_ma_and_expanding_mean() -> None:
    df = make_df()
    ma = prepare_strategy(df, MovingAverageCrossover(fast=2, slow=4))
    expanding = prepare_strategy(df, CausalExpandingMean())
    assert len(ma) == len(df)
    assert len(expanding) == len(df)


def test_prepare_strategy_rejects_next_bar_lookahead() -> None:
    with pytest.raises(SystemExit, match="look-ahead|future data"):
        prepare_strategy(make_df(), NextBarLookAhead())


def test_prepare_strategy_rejects_full_sample_zscore() -> None:
    with pytest.raises(SystemExit, match="look-ahead|future data"):
        prepare_strategy(make_df(), FullSampleZScore())


def test_prepare_strategy_rejects_modified_ohlcv_values() -> None:
    with pytest.raises(SystemExit, match="OHLCV values"):
        prepare_strategy(make_df(), MutatingPriceStrategy())


def test_prepare_strategy_rejects_wrong_index() -> None:
    with pytest.raises(SystemExit, match="preserve"):
        prepare_strategy(make_df(), IndexChangingStrategy())


def test_prepare_strategy_rejects_non_finite_signals() -> None:
    with pytest.raises(SystemExit, match="NaN"):
        prepare_strategy(make_df(), NaNSignalStrategy())


def test_prepare_strategy_rejects_non_binary_signals() -> None:
    with pytest.raises(SystemExit, match="only 0"):
        prepare_strategy(make_df(), NonBinaryStrategy())


def test_prepare_strategy_rejects_non_dataframe() -> None:
    class BadReturn(Strategy):
        name = "bad-return"

        def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
            return None  # type: ignore[return-value]

    with pytest.raises(SystemExit, match="DataFrame"):
        prepare_strategy(make_df(), BadReturn())


def test_prepare_strategy_rejects_missing_ohlcv_columns() -> None:
    class DropColumns(Strategy):
        name = "drop-columns"

        def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
            return df[["close"]].assign(signal=1)

    with pytest.raises(SystemExit, match="OHLCV"):
        prepare_strategy(make_df(), DropColumns())


def test_prepare_strategy_rejects_missing_signal() -> None:
    class MissingSignal(Strategy):
        name = "missing"

        def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
            return df

    with pytest.raises(SystemExit, match="signal"):
        prepare_strategy(make_df(), MissingSignal())


def test_ma_helpers_match_strategy_output() -> None:
    df = make_df()
    prepared = generate_signals(add_moving_averages(df, 2, 4))
    strategy_prepared = MovingAverageCrossover(fast=2, slow=4).prepare(df)
    pd.testing.assert_frame_equal(prepared, strategy_prepared)
