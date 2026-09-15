from dataclasses import dataclass
from typing import Final

import polars as pl

UTC_TIME: Final = pl.Datetime("ns", "UTC")
REQUEST_SCHEMA: Final = pl.Schema(
    {
        "event_id": pl.String,
        "symbol": pl.String,
        "trigger_ts": UTC_TIME,
        "available_at": UTC_TIME,
        "reference_price": pl.Float64,
        "trigger_price": pl.Float64,
        "entry_ts": UTC_TIME,
        "exit_ts": UTC_TIME,
    }
)
BAR_SCHEMA: Final = pl.Schema(
    {
        "symbol": pl.String,
        "timestamp": UTC_TIME,
        **dict.fromkeys(("open", "high", "low", "close"), pl.Float64),
    }
)
GRID_SCHEMA: Final = pl.Schema({"event_id": pl.String, "timestamp": UTC_TIME})
OUTCOME_SCHEMA: Final = pl.Schema(
    {
        **REQUEST_SCHEMA,
        **dict.fromkeys(
            (
                "entry_open",
                "exit_open",
                "reference_return",
                "recovery_fraction",
                "favorable_reference_return",
                "adverse_reference_return",
            ),
            pl.Float64,
        ),
        "first_recovery_at": UTC_TIME,
        "label_available_at": UTC_TIME,
    }
)
EXCLUSION_SCHEMA: Final = pl.Schema(
    {"event_id": pl.String, "symbol": pl.String, "reason": pl.String, "missing_minutes": pl.UInt32}
)


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    """Diagnostic fixed-horizon labels and explicit missing-minute exclusions."""

    outcomes: pl.DataFrame
    exclusions: pl.DataFrame


class RecoveryInputError(ValueError):
    """Malformed normalized inputs; callers must repair their source contract."""


def normalize(frame: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    for name, dtype in schema.items():
        if name not in frame.columns:
            raise RecoveryInputError(f"missing required column: {name}")
        actual = frame.schema[name]
        if dtype == UTC_TIME:
            if actual not in [pl.Datetime(unit, "UTC") for unit in ("ms", "us", "ns")]:
                raise RecoveryInputError(f"{name} must be a UTC datetime")
            if (
                name != "available_at"
                and frame.filter(pl.col(name).dt.epoch("ns") % 60_000_000_000 != 0).height
            ):
                raise RecoveryInputError(f"{name} must be minute aligned")
        elif dtype == pl.Float64:
            if not actual.is_numeric():
                raise RecoveryInputError(f"{name} must be numeric")
            if frame.filter(
                (pl.col(name) <= 0) | ~pl.col(name).cast(pl.Float64).is_finite()
            ).height:
                raise RecoveryInputError(f"{name} must be positive and finite")
        elif actual != dtype:
            raise RecoveryInputError(f"{name} must have dtype {dtype}")
        if frame[name].null_count():
            raise RecoveryInputError(f"{name} cannot be null")
        if dtype == pl.String and frame.filter(pl.col(name).str.strip_chars() == "").height:
            raise RecoveryInputError(f"{name} cannot be empty")
    return frame.select(pl.col(name).cast(dtype) for name, dtype in schema.items())


def validate_inputs(bars: pl.DataFrame, requests: pl.DataFrame, grid: pl.DataFrame) -> None:
    for frame, keys in (
        (bars, ["symbol", "timestamp"]),
        (requests, ["event_id"]),
        (grid, ["event_id", "timestamp"]),
    ):
        if frame.select(keys).is_duplicated().any():
            raise RecoveryInputError(f"records must be unique on {keys}")
    if bars.filter(
        (pl.col("low") > pl.min_horizontal("open", "close"))
        | (pl.col("high") < pl.max_horizontal("open", "close"))
        | (pl.col("low") > pl.col("high"))
    ).height:
        raise RecoveryInputError("inconsistent OHLC prices")
    if requests.filter(
        (pl.col("available_at") < pl.col("trigger_ts") + pl.duration(minutes=1))
        | (pl.col("entry_ts") < pl.col("available_at"))
        | (pl.col("exit_ts") <= pl.col("entry_ts"))
    ).height:
        raise RecoveryInputError("request timestamps must be causal")
    if requests.filter(pl.col("reference_price") == pl.col("trigger_price")).height:
        raise RecoveryInputError("recovery requires nonzero displacement")
    if grid.join(requests.select("event_id"), on="event_id", how="anti").height:
        raise RecoveryInputError("grid contains unknown event_id")
    bounds = requests.join(
        grid.group_by("event_id").agg(
            pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last")
        ),
        on="event_id",
        how="left",
    )
    if bounds.filter(
        pl.col("first").is_null()
        | (pl.col("first") != pl.col("entry_ts"))
        | (pl.col("last") != pl.col("exit_ts"))
    ).height:
        raise RecoveryInputError("grid must span entry through exit exactly")
