"""Software-only fixed-horizon contracts; no empirical financial evidence."""

from datetime import timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from liq.datasets.rolling_shock import measure_recovery


def test_full_horizon_after_early_recovery(recovery_inputs):
    result = measure_recovery(*recovery_inputs)
    row = result.outcomes.row(0, named=True)
    assert result.exclusions.is_empty()
    assert row["entry_open"] == 90
    assert row["exit_open"] == 95
    assert row["reference_return"] == pytest.approx(95 / 90 - 1)
    assert row["recovery_fraction"] == pytest.approx(0.5)
    assert row["favorable_reference_return"] == pytest.approx(101 / 90 - 1)
    assert row["adverse_reference_return"] == 0
    assert row["first_recovery_at"] == row["entry_ts"] + timedelta(minutes=1)
    assert row["label_available_at"] == row["exit_ts"]


def test_upward_shock_diagnostic(recovery_inputs):
    bars, requests, grid = recovery_inputs
    bars = bars.with_columns(
        (200 - pl.col("open")).alias("open"),
        (200 - pl.col("low")).alias("high"),
        (200 - pl.col("high")).alias("low"),
        (200 - pl.col("close")).alias("close"),
    ).with_columns(pl.when(pl.col("low") <= 0).then(1.0).otherwise(pl.col("low")).alias("low"))
    requests = requests.with_columns(pl.lit(110.0).alias("trigger_price"))
    row = measure_recovery(bars, requests, grid).outcomes.row(0, named=True)
    assert row["reference_return"] == pytest.approx(105 / 110 - 1)
    assert row["recovery_fraction"] == pytest.approx(0.5)
    assert row["favorable_reference_return"] == pytest.approx(1 - 99 / 110)


@pytest.mark.parametrize("removed", [0, 1, 2, 3])
def test_missing_required_minute_excludes_even_after_recovery(recovery_inputs, removed):
    bars, requests, grid = recovery_inputs
    bars = bars.filter(pl.int_range(pl.len()) != removed)
    result = measure_recovery(bars, requests, grid)
    assert result.outcomes.is_empty()
    assert result.exclusions["reason"].to_list() == ["incomplete_horizon"]
    assert result.exclusions["missing_minutes"].to_list() == [1]


def test_exit_bar_and_future_values_do_not_leak(recovery_inputs):
    bars, requests, grid = recovery_inputs
    baseline = measure_recovery(*recovery_inputs)
    exit_ts = requests["exit_ts"][0]
    changed = bars.with_columns(
        pl.when(pl.col("timestamp") == exit_ts).then(1e9).otherwise(pl.col("high")).alias("high"),
        pl.when(pl.col("timestamp") == exit_ts).then(1.0).otherwise(pl.col("low")).alias("low"),
        pl.when(pl.col("timestamp") == exit_ts).then(1e8).otherwise(pl.col("close")).alias("close"),
    )
    future = changed.tail(1).with_columns(pl.col("timestamp") + timedelta(minutes=1))
    assert_frame_equal(
        baseline.outcomes, measure_recovery(pl.concat([changed, future]), requests, grid).outcomes
    )


def test_last_completed_close_is_available_at_exit(recovery_inputs):
    bars, requests, grid = recovery_inputs
    bars = bars.with_columns(pl.lit(99.0).alias("close"), pl.lit(102.0).alias("high"))
    assert measure_recovery(bars, requests, grid).outcomes["first_recovery_at"][0] is None
    bars = bars.with_columns(
        pl.when(pl.col("timestamp") == requests["exit_ts"][0] - timedelta(minutes=1))
        .then(100.0)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    assert (
        measure_recovery(bars, requests, grid).outcomes["first_recovery_at"][0]
        == requests["exit_ts"][0]
    )


def test_empty_inputs_keep_schemas(recovery_inputs):
    baseline = measure_recovery(*recovery_inputs)
    empty = measure_recovery(*(frame.head(0) for frame in recovery_inputs))
    assert empty.outcomes.schema == baseline.outcomes.schema
    assert empty.exclusions.schema == baseline.exclusions.schema


@pytest.mark.parametrize("frame_index", [0, 1, 2])
def test_duplicate_records_rejected(recovery_inputs, frame_index):
    inputs = list(recovery_inputs)
    inputs[frame_index] = pl.concat([inputs[frame_index], inputs[frame_index].head(1)])
    with pytest.raises(ValueError, match="unique"):
        measure_recovery(*inputs)


@pytest.mark.parametrize("endpoint", [0, 3])
def test_truncated_grid_rejected(recovery_inputs, endpoint):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="entry.*exit"):
        measure_recovery(bars, requests, grid.filter(pl.int_range(pl.len()) != endpoint))


@pytest.mark.parametrize("column", ["reference_price", "trigger_price"])
@pytest.mark.parametrize("price", [0.0, -1.0, float("nan"), float("inf"), None])
def test_invalid_request_prices_rejected(recovery_inputs, column, price):
    bars, requests, grid = recovery_inputs
    requests = requests.with_columns(pl.lit(price, dtype=pl.Float64).alias(column))
    with pytest.raises(ValueError):
        measure_recovery(bars, requests, grid)


@pytest.mark.parametrize("column", ["open", "high", "low", "close"])
def test_invalid_ohlc_rejected(recovery_inputs, column):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError):
        measure_recovery(bars.with_columns(pl.lit(-1.0).alias(column)), requests, grid)


@pytest.mark.parametrize("column", ["entry_ts", "available_at", "exit_ts"])
def test_noncausal_timing_rejected(recovery_inputs, column):
    bars, requests, grid = recovery_inputs
    requests = requests.with_columns(pl.col("trigger_ts").alias(column))
    with pytest.raises(ValueError, match="causal"):
        measure_recovery(bars, requests, grid)


def test_zero_displacement_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="displacement"):
        measure_recovery(
            bars, requests.with_columns(pl.col("reference_price").alias("trigger_price")), grid
        )
