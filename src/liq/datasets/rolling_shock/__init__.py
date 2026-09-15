import polars as pl

from liq.datasets.rolling_shock.contracts import (
    BAR_SCHEMA,
    EXCLUSION_SCHEMA,
    GRID_SCHEMA,
    OUTCOME_SCHEMA,
    REQUEST_SCHEMA,
    RecoveryInputError,
    RecoveryResult,
    normalize,
    validate_inputs,
)


def measure_recovery(
    bars: pl.DataFrame, requests: pl.DataFrame, expected_minutes: pl.DataFrame
) -> RecoveryResult:
    """Measure complete entry-open to exit-open diagnostic labels, never trade P&L.

    The caller supplies every required regular-session minute from its exchange
    calendar, including entry and exit. Session gaps cannot be inferred here.
    Trigger timestamps identify bar starts; information is available no earlier
    than their close. Bar starts are UTC minute boundaries. Missing required bars
    exclude the whole event, even when reference recovery happened earlier.

    Path extrema use completed closes relative to entry, signed toward reference,
    including zero as the initial excursion. First recovery uses close availability
    (bar start plus one minute). Exit-bar high/low/close never enter a label.
    """
    normalized_bars = normalize(bars, BAR_SCHEMA)
    requests = normalize(requests, REQUEST_SCHEMA)
    grid = normalize(expected_minutes, GRID_SCHEMA)
    validate_inputs(bars, requests, grid)
    bars = normalized_bars
    if requests.is_empty():
        return RecoveryResult(
            pl.DataFrame(schema=OUTCOME_SCHEMA), pl.DataFrame(schema=EXCLUSION_SCHEMA)
        )

    observations = grid.join(requests, on="event_id").join(
        bars, on=["symbol", "timestamp"], how="left"
    )
    exclusions = (
        observations.group_by("event_id", "symbol")
        .agg(pl.col("open").null_count().alias("missing_minutes"))
        .filter(pl.col("missing_minutes") > 0)
        .with_columns(pl.lit("incomplete_horizon").alias("reason"))
        .select(pl.col(name).cast(dtype) for name, dtype in EXCLUSION_SCHEMA.items())
        .sort("event_id")
    )
    observations = observations.join(exclusions.select("event_id"), on="event_id", how="anti")
    if observations.is_empty():
        return RecoveryResult(pl.DataFrame(schema=OUTCOME_SCHEMA), exclusions)

    endpoints = observations.group_by("event_id").agg(
        pl.col("open")
        .filter(pl.col("timestamp") == pl.col("entry_ts"))
        .first()
        .alias("entry_open"),
        pl.col("open").filter(pl.col("timestamp") == pl.col("exit_ts")).first().alias("exit_open"),
    )
    path = (
        observations.join(endpoints, on="event_id")
        .filter(pl.col("timestamp") + pl.duration(minutes=1) <= pl.col("exit_ts"))
        .with_columns(
            (pl.col("reference_price") - pl.col("trigger_price")).sign().alias("direction")
        )
        .with_columns(
            ((pl.col("close") / pl.col("entry_open") - 1) * pl.col("direction")).alias("excursion"),
            ((pl.col("close") - pl.col("reference_price")) * pl.col("direction") >= 0).alias(
                "recovered"
            ),
        )
        .group_by("event_id")
        .agg(
            pl.col("excursion").max().alias("favorable_reference_return"),
            pl.col("excursion").min().alias("adverse_reference_return"),
            (pl.col("timestamp") + pl.duration(minutes=1))
            .filter(pl.col("recovered"))
            .min()
            .alias("first_recovery_at"),
        )
    )
    outcomes = (
        requests.join(endpoints, on="event_id")
        .join(path, on="event_id")
        .with_columns(
            (pl.col("exit_open") / pl.col("entry_open") - 1).alias("reference_return"),
            (
                (pl.col("exit_open") - pl.col("trigger_price"))
                / (pl.col("reference_price") - pl.col("trigger_price"))
            ).alias("recovery_fraction"),
            pl.max_horizontal("favorable_reference_return", pl.lit(0.0)).alias(
                "favorable_reference_return"
            ),
            pl.min_horizontal("adverse_reference_return", pl.lit(0.0)).alias(
                "adverse_reference_return"
            ),
            pl.col("exit_ts").alias("label_available_at"),
        )
        .select(pl.col(name).cast(dtype) for name, dtype in OUTCOME_SCHEMA.items())
        .sort("event_id")
    )
    return RecoveryResult(outcomes, exclusions)


__all__ = ["RecoveryInputError", "RecoveryResult", "measure_recovery"]
