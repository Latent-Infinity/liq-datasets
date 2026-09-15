"""DEV_SMOKE_ONLY arithmetic examples; not market or research evidence."""

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest


@pytest.fixture
def recovery_inputs() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    start = datetime(2020, 1, 2, 15, 0, tzinfo=UTC)
    times = [start + timedelta(minutes=index) for index in range(4)]
    bars = pl.DataFrame(
        {
            "symbol": ["UNIT"] * 4,
            "timestamp": times,
            "open": [90.0, 101.0, 92.0, 95.0],
            "high": [102.0, 102.0, 96.0, 200.0],
            "low": [89.0, 90.0, 89.0, 1.0],
            "close": [101.0, 91.0, 94.0, 180.0],
        }
    )
    requests = pl.DataFrame(
        {
            "event_id": ["event"],
            "symbol": ["UNIT"],
            "trigger_ts": [start - timedelta(minutes=1)],
            "available_at": [start],
            "reference_price": [100.0],
            "trigger_price": [90.0],
            "entry_ts": [times[0]],
            "exit_ts": [times[-1]],
        }
    )
    expected = pl.DataFrame({"event_id": ["event"] * 4, "timestamp": times})
    return bars, requests, expected
