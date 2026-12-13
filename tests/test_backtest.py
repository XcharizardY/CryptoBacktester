import pandas as pd
import pytest

from crypto_backtester.backtest import run_strategy_window


def make_prepared(count: int = 8) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=count, freq="D", tz="UTC")
    close = [100.0 + i for i in range(count)]
    return pd.DataFrame(
        {
            "open": close,
            "high": [price + 1 for price in close],
            "low": [price - 1 for price in close],
            "close": close,
            "volume": [1.0] * count,
            "signal": [1] * count,
        },
        index=index,
    )


def test_run_strategy_window_can_start_flat_for_held_out_test() -> None:
    prepared = make_prepared()
    start_ms = int(prepared.index[2].timestamp() * 1000)
    end_ms = int(prepared.index[7].timestamp() * 1000)

    result = run_strategy_window(
        prepared,
        start_ms,
        end_ms,
        1000.0,
        0.0,
        0.0,
        1.0,
        carry_warmup_signal=False,
    )

    assert result.initial_signal is False
    assert len(result.trades) == 1
    assert result.trades[0].entry_time == prepared.index[3]


def test_run_strategy_window_can_carry_warmup_position() -> None:
    prepared = make_prepared()
    start_ms = int(prepared.index[2].timestamp() * 1000)
    end_ms = int(prepared.index[7].timestamp() * 1000)

    result = run_strategy_window(
        prepared,
        start_ms,
        end_ms,
        1000.0,
        0.0,
        0.0,
        1.0,
        carry_warmup_signal=True,
    )

    assert result.initial_signal is True
    assert len(result.trades) == 1
    assert result.trades[0].entry_time == prepared.index[2]


def test_run_strategy_window_requires_two_evaluation_bars() -> None:
    prepared = make_prepared()
    start_ms = int(prepared.index[2].timestamp() * 1000)
    end_ms = start_ms

    with pytest.raises(SystemExit, match="Not enough evaluation candles"):
        run_strategy_window(
            prepared,
            start_ms,
            end_ms,
            1000.0,
            0.0,
            0.0,
            1.0,
        )
