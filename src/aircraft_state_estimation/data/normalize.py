"""Non-destructive normalization and configurable cleaning of state vectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from .schema import (
    BOOLEAN_COLUMNS,
    CANONICAL_COLUMNS,
    COLUMN_ALIASES,
    NUMERIC_COLUMNS,
    OPTIONAL_CANONICAL_COLUMNS,
    QUALITY_FLAGS,
    REQUIRED_INPUT_COLUMNS,
    SCHEMA_VERSION,
    STRING_COLUMNS,
)


@dataclass(frozen=True)
class NormalizationConfig:
    """Thresholds used for flags and the optional cleaning pass."""

    maximum_contact_age_s: float = 15.0
    maximum_position_age_s: float = 15.0
    maximum_ground_speed_mps: float = 400.0
    maximum_vertical_rate_mps: float = 100.0
    remove_ground_states: bool = True
    require_fresh_contact: bool = True
    require_fresh_position: bool = True
    deduplicate_aircraft_timestamps: bool = True


def _coalesce_aliased_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename aliases while rejecting ambiguous duplicate meanings."""
    result = df.copy()
    for source, destination in COLUMN_ALIASES.items():
        if source not in result.columns or source == destination:
            continue
        if destination in result.columns:
            raise ValueError(
                f"Ambiguous columns {source!r} and {destination!r} both map to "
                f"{destination!r}"
            )
        result = result.rename(columns={source: destination})
    return result


def _parse_boolean(series: pd.Series, column: str) -> pd.Series:
    """Parse common boolean encodings without treating unknown values as false."""
    if isinstance(series.dtype, pd.BooleanDtype):
        return series

    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "t": True,
        "f": False,
    }
    parsed = normalized.map(mapping).astype("boolean")
    invalid = series.notna() & parsed.isna()
    if invalid.any():
        examples = series.loc[invalid].astype(str).drop_duplicates().head(5).tolist()
        raise ValueError(f"Unrecognized boolean values in {column!r}: {examples}")
    return parsed


def normalize_state_vectors(
    frame: pd.DataFrame,
    *,
    source: str,
    source_file: str | None = None,
    source_member: str | None = None,
    config: NormalizationConfig | None = None,
) -> pd.DataFrame:
    """Normalize an OpenSky-like frame without dropping suspicious rows.

    Invalid and questionable observations are retained and represented by
    quality flags. Use :func:`clean_state_vectors` to create a model-ready
    subset under an explicit filtering policy.
    """
    if not source.strip():
        raise ValueError("source must be a non-empty string")
    config = config or NormalizationConfig()
    df = _coalesce_aliased_columns(frame)

    missing_required = REQUIRED_INPUT_COLUMNS - set(df.columns)
    if missing_required:
        raise ValueError(
            f"Missing required state-vector columns: {sorted(missing_required)}"
        )

    for column in OPTIONAL_CANONICAL_COLUMNS - set(df.columns):
        df[column] = pd.NA

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Float64")

    for column in STRING_COLUMNS:
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].mask(df[column].eq(""), pd.NA)

    df["icao24"] = df["icao24"].str.lower()
    for column in BOOLEAN_COLUMNS:
        df[column] = _parse_boolean(df[column], column)

    original_heading = df["heading_deg"].copy()
    df["heading_deg"] = original_heading.mod(360)
    df["datetime_utc"] = pd.to_datetime(
        df["timestamp_s"], unit="s", utc=True, errors="coerce"
    )
    df["position_age_s"] = (
        df["timestamp_s"] - df["last_position_update_s"]
    ).astype("Float64")
    df["contact_age_s"] = (
        df["timestamp_s"] - df["last_contact_s"]
    ).astype("Float64")

    df["flag_invalid_timestamp"] = (
        df["timestamp_s"].isna() | df["datetime_utc"].isna()
    )
    df["flag_invalid_icao24"] = ~df["icao24"].str.fullmatch(
        r"[0-9a-f]{6}", na=False
    )
    df["flag_missing_position"] = (
        df["latitude_deg"].isna() | df["longitude_deg"].isna()
    )
    df["flag_invalid_coordinates"] = (
        df["latitude_deg"].notna()
        & ~df["latitude_deg"].between(-90, 90)
    ) | (
        df["longitude_deg"].notna()
        & ~df["longitude_deg"].between(-180, 180)
    )
    df["flag_invalid_heading"] = original_heading.notna() & ~original_heading.between(
        0, 360, inclusive="left"
    )
    df["flag_negative_speed"] = df["ground_speed_mps"].lt(0).fillna(False)
    df["flag_excessive_ground_speed"] = (
        df["ground_speed_mps"].gt(config.maximum_ground_speed_mps).fillna(False)
    )
    df["flag_excessive_vertical_rate"] = (
        df["vertical_rate_mps"]
        .abs()
        .gt(config.maximum_vertical_rate_mps)
        .fillna(False)
    )
    df["flag_future_position_update"] = df["position_age_s"].lt(0).fillna(False)
    df["flag_future_contact"] = df["contact_age_s"].lt(0).fillna(False)
    df["flag_stale_position"] = (
        df["position_age_s"].gt(config.maximum_position_age_s).fillna(False)
    )
    df["flag_stale_contact"] = (
        df["contact_age_s"].gt(config.maximum_contact_age_s).fillna(False)
    )

    valid_duplicate_key = df["timestamp_s"].notna() & df["icao24"].notna()
    duplicate_flag = pd.Series(False, index=df.index)
    duplicate_flag.loc[valid_duplicate_key] = df.loc[valid_duplicate_key].duplicated(
        subset=["icao24", "timestamp_s"], keep=False
    )
    df["flag_duplicate_aircraft_timestamp"] = duplicate_flag

    df["source"] = source
    df["source_file"] = source_file
    df["source_member"] = source_member
    df["schema_version"] = SCHEMA_VERSION

    canonical = list(CANONICAL_COLUMNS) + list(QUALITY_FLAGS)
    # Preserve source-only columns such as Trino's hour and serials after the
    # stable canonical prefix. They can aid auditing but are never required by
    # downstream modeling code.
    extras = [column for column in df.columns if column not in canonical]
    return df.loc[:, canonical + extras]


def clean_state_vectors(
    frame: pd.DataFrame,
    *,
    config: NormalizationConfig | None = None,
) -> pd.DataFrame:
    """Apply an explicit, reproducible model-data filtering policy."""
    config = config or NormalizationConfig()
    missing_flags = set(QUALITY_FLAGS) - set(frame.columns)
    if missing_flags:
        raise ValueError(
            "Frame must be normalized before cleaning; missing flags: "
            f"{sorted(missing_flags)}"
        )

    df = frame.copy()
    keep = ~(
        df["flag_invalid_timestamp"]
        | df["flag_invalid_icao24"]
        | df["flag_missing_position"]
        | df["flag_invalid_coordinates"]
        | df["flag_future_position_update"]
        | df["flag_future_contact"]
    )
    if config.require_fresh_contact:
        keep &= df["contact_age_s"].notna() & ~df["flag_stale_contact"]
    if config.require_fresh_position:
        keep &= df["position_age_s"].notna() & ~df["flag_stale_position"]
    if config.remove_ground_states:
        # Unknown ground status is retained; unknown must not silently mean true.
        keep &= ~df["on_ground"].eq(True).fillna(False)

    df = df.loc[keep].copy()
    if config.deduplicate_aircraft_timestamps:
        # A deterministic newest-contact rule handles overlapping source files.
        df = df.sort_values(
            ["icao24", "timestamp_s", "last_contact_s"],
            na_position="first",
            kind="stable",
        ).drop_duplicates(["icao24", "timestamp_s"], keep="last")

    return df.sort_values(["icao24", "timestamp_s"], kind="stable").reset_index(
        drop=True
    )


def quality_report(
    normalized: pd.DataFrame,
    *,
    cleaned: pd.DataFrame | None = None,
    config: NormalizationConfig | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable audit report for one normalized batch."""
    config = config or NormalizationConfig()
    missing_flags = set(QUALITY_FLAGS) - set(normalized.columns)
    if missing_flags:
        raise ValueError(f"Missing normalization flags: {sorted(missing_flags)}")

    missingness = {
        column: float(value)
        for column, value in normalized[list(CANONICAL_COLUMNS)].isna().mean().items()
    }
    flag_counts = {
        flag: int(normalized[flag].fillna(False).sum()) for flag in QUALITY_FLAGS
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "input_rows": len(normalized),
        "cleaned_rows": len(cleaned) if cleaned is not None else None,
        "unique_aircraft": int(normalized["icao24"].dropna().nunique()),
        "missing_fraction": missingness,
        "quality_flag_counts": flag_counts,
        "configuration": asdict(config),
    }
    if len(normalized):
        report["timestamp_min_s"] = _optional_float(normalized["timestamp_s"].min())
        report["timestamp_max_s"] = _optional_float(normalized["timestamp_s"].max())
    return report


def _optional_float(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)
