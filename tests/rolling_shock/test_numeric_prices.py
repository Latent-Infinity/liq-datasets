from decimal import Decimal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from liq.datasets.rolling_shock import RecoveryInputError, measure_recovery


@pytest.mark.parametrize("dtype", [pl.Decimal(38, 8), pl.Int64, pl.UInt64])
def test_native_numeric_prices_produce_float_labels_without_mutation(recovery_inputs, dtype):
    bars, requests, grid = recovery_inputs
    bars = bars.with_columns(pl.col("open", "high", "low", "close").cast(dtype))
    requests = requests.with_columns(pl.col("reference_price", "trigger_price").cast(dtype))
    original = bars.clone()
    baseline = measure_recovery(*recovery_inputs)
    result = measure_recovery(bars, requests, grid)
    assert_frame_equal(result.outcomes, baseline.outcomes)
    assert_frame_equal(bars, original)
    assert result.outcomes["entry_open"].dtype == pl.Float64


@pytest.mark.parametrize("value", [Decimal("0"), Decimal("-1"), None])
def test_invalid_native_decimal_prices_rejected(recovery_inputs, value):
    bars, requests, grid = recovery_inputs
    bars = bars.with_columns(pl.col("open", "high", "low", "close").cast(pl.Decimal(38, 8)))
    with pytest.raises(RecoveryInputError, match="positive|finite|null"):
        measure_recovery(
            bars.with_columns(pl.lit(value, dtype=pl.Decimal(38, 8)).alias("open")), requests, grid
        )


def test_native_decimal_geometry_rejected_before_float_rounding(recovery_inputs):
    bars, requests, grid = recovery_inputs
    bars = bars.with_columns(
        pl.lit(Decimal("10000000000000000.00000001")).alias("open"),
        pl.lit(Decimal("10000000000000000.00000000")).alias("high"),
        pl.lit(Decimal("9999999999999999.00000000")).alias("low"),
        pl.lit(Decimal("10000000000000000.00000000")).alias("close"),
    )
    with pytest.raises(RecoveryInputError, match="inconsistent OHLC"):
        measure_recovery(bars, requests, grid)


def test_decimal_request_null_rejected(recovery_inputs):
    bars, requests, grid = recovery_inputs
    requests = requests.with_columns(pl.lit(None, dtype=pl.Decimal(38, 8)).alias("reference_price"))
    with pytest.raises(RecoveryInputError, match="null"):
        measure_recovery(bars, requests, grid)
