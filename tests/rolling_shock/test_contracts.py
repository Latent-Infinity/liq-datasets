from datetime import timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from liq.datasets.rolling_shock import measure_recovery


@pytest.mark.parametrize("frame_index", [0, 1, 2])
def test_missing_columns_rejected(recovery_inputs, frame_index):
    inputs = list(recovery_inputs)
    inputs[frame_index] = inputs[frame_index].drop(inputs[frame_index].columns[0])
    with pytest.raises(ValueError, match="required column"):
        measure_recovery(*inputs)


@pytest.mark.parametrize("zone", [None, "America/New_York"])
def test_non_utc_bar_times_rejected(recovery_inputs, zone):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="UTC"):
        measure_recovery(
            bars.with_columns(pl.col("timestamp").dt.replace_time_zone(zone)), requests, grid
        )


def test_subminute_grid_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="minute aligned"):
        measure_recovery(
            bars, requests, grid.with_columns(pl.col("timestamp") + timedelta(seconds=1))
        )


def test_availability_latency_can_be_subminute(recovery_inputs):
    bars, requests, grid = recovery_inputs
    requests = requests.with_columns(
        pl.col("trigger_ts") - timedelta(minutes=1),
        pl.col("available_at") - timedelta(seconds=30),
    )
    assert measure_recovery(bars, requests, grid).outcomes.height == 1


def test_submicrosecond_availability_does_not_round_down(recovery_inputs):
    bars, requests, grid = recovery_inputs
    requests = requests.with_columns(
        pl.col("available_at").cast(pl.Datetime("ns", "UTC")) + pl.duration(nanoseconds=1)
    )
    with pytest.raises(ValueError, match="causal"):
        measure_recovery(bars, requests, grid)


@pytest.mark.parametrize("value", ["", " "])
def test_empty_ids_rejected(recovery_inputs, value):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="empty"):
        measure_recovery(bars, requests.with_columns(pl.lit(value).alias("event_id")), grid)


def test_wrong_id_type_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="dtype"):
        measure_recovery(bars, requests.with_columns(pl.lit(1).alias("event_id")), grid)


def test_string_price_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="numeric"):
        measure_recovery(bars.with_columns(pl.col("open").cast(pl.String)), requests, grid)


def test_inconsistent_ohlc_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="inconsistent"):
        measure_recovery(bars.with_columns(pl.lit(1.0).alias("high")), requests, grid)


def test_unknown_grid_event_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="unknown event"):
        measure_recovery(bars, requests, grid.with_columns(pl.lit("unknown").alias("event_id")))


def test_empty_grid_with_nonempty_requests_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    with pytest.raises(ValueError, match="entry.*exit"):
        measure_recovery(bars, requests, grid.head(0))


def test_mixed_completed_and_incomplete_requests(recovery_inputs):
    bars, requests, grid = recovery_inputs
    other = requests.with_columns(
        pl.lit("other").alias("event_id"), pl.lit("ABSENT").alias("symbol")
    )
    grids = pl.concat([grid, grid.with_columns(pl.lit("other").alias("event_id"))])
    result = measure_recovery(bars, pl.concat([requests, other]), grids)
    assert result.outcomes["event_id"].to_list() == ["event"]
    assert result.exclusions["event_id"].to_list() == ["other"]
    assert result.exclusions["missing_minutes"].to_list() == [4]


def test_row_order_does_not_change_result(recovery_inputs):
    original = measure_recovery(*recovery_inputs)
    reversed_result = measure_recovery(*(frame.reverse() for frame in recovery_inputs))
    assert_frame_equal(original.outcomes, reversed_result.outcomes)


def test_input_shift_changes_outcome_instead_of_reusing_previous_label(recovery_inputs):
    bars, requests, grid = recovery_inputs
    shifted = bars.with_columns(pl.col("timestamp") + timedelta(minutes=1))
    result = measure_recovery(shifted, requests, grid)
    assert result.outcomes.is_empty()
    assert result.exclusions["missing_minutes"].to_list() == [1]


def test_adverse_path_uses_close_and_reference_direction(recovery_inputs):
    bars, requests, grid = recovery_inputs
    bars = bars.with_columns(pl.lit(89.0).alias("close"), pl.lit(88.0).alias("low"))
    row = measure_recovery(bars, requests, grid).outcomes.row(0, named=True)
    assert row["adverse_reference_return"] == pytest.approx(89 / 90 - 1)
    assert row["favorable_reference_return"] == 0.0
    assert row["first_recovery_at"] is None
