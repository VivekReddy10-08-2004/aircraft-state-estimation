"""Construct continuous aircraft trajectories from normalized state vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrajectoryConfig:
    maximum_gap_s: float = 120.0
    maximum_implied_speed_mps: float = 450.0
    maximum_implied_vertical_speed_mps: float = 100.0
    minimum_points: int = 6
    boundary_tolerance_s: float = 10.0

    def __post_init__(self) -> None:
        positive = (
            self.maximum_gap_s,
            self.maximum_implied_speed_mps,
            self.maximum_implied_vertical_speed_mps,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Trajectory limits must be finite and positive")
        if (
            isinstance(self.minimum_points, bool)
            or not isinstance(self.minimum_points, int)
            or self.minimum_points <= 0
        ):
            raise ValueError("minimum_points must be a positive integer")
        if not np.isfinite(self.boundary_tolerance_s) or self.boundary_tolerance_s < 0:
            raise ValueError("boundary_tolerance_s must be finite and nonnegative")


def construct_trajectories(
    frame: pd.DataFrame,
    *,
    config: TrajectoryConfig | None = None,
    apply_jump_checks: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment rows using time gaps and implausible geographic jumps.

    Returns the observations with trajectory metadata and a one-row-per-track
    summary. Short tracks are retained and flagged rather than silently lost.
    When jump checks are disabled, their output flags remain present and false.
    """
    config = config or TrajectoryConfig()
    required = {"icao24", "timestamp_s", "latitude_deg", "longitude_deg"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing trajectory columns: {sorted(missing)}")

    df = frame.sort_values(["icao24", "timestamp_s"], kind="stable").copy()
    grouped = df.groupby("icao24", sort=False, dropna=False)
    df["delta_time_s"] = grouped["timestamp_s"].diff().astype("Float64")
    previous_lat = grouped["latitude_deg"].shift()
    previous_lon = grouped["longitude_deg"].shift()
    distance_m = _haversine_m(
        previous_lat,
        previous_lon,
        df["latitude_deg"],
        df["longitude_deg"],
    )
    df["step_distance_m"] = pd.Series(distance_m, index=df.index, dtype="Float64")
    positive_time = df["delta_time_s"].gt(0)
    df["implied_ground_speed_mps"] = (
        df["step_distance_m"] / df["delta_time_s"].where(positive_time)
    ).astype("Float64")
    altitude = _preferred_altitude_m(df)
    previous_altitude = altitude.groupby(df["icao24"], sort=False, dropna=False).shift()
    df["implied_vertical_speed_mps"] = (
        (altitude - previous_altitude).abs() / df["delta_time_s"].where(positive_time)
    ).astype("Float64")

    first_for_aircraft = grouped.cumcount().eq(0)
    invalid_time_order = df["delta_time_s"].le(0).fillna(False)
    excessive_gap = df["delta_time_s"].gt(config.maximum_gap_s).fillna(False)
    if apply_jump_checks:
        position_jump = (
            df["implied_ground_speed_mps"]
            .gt(config.maximum_implied_speed_mps)
            .fillna(False)
        )
        altitude_jump = (
            df["implied_vertical_speed_mps"]
            .gt(config.maximum_implied_vertical_speed_mps)
            .fillna(False)
        )
    else:
        position_jump = pd.Series(False, index=df.index)
        altitude_jump = pd.Series(False, index=df.index)
    df["segment_break_time_gap"] = excessive_gap
    df["segment_break_position_jump"] = position_jump
    df["segment_break_altitude_jump"] = altitude_jump
    df["segment_break_nonpositive_time"] = invalid_time_order
    new_segment = (
        first_for_aircraft
        | excessive_gap
        | position_jump
        | altitude_jump
        | invalid_time_order
    )
    segment_number = new_segment.groupby(df["icao24"], dropna=False).cumsum() - 1
    df["trajectory_number"] = segment_number.astype("Int64")
    df["trajectory_id"] = (
        df["icao24"].astype("string")
        + ":"
        + df["trajectory_number"].astype("string").str.zfill(4)
    )
    df["sequence_index"] = (
        df.groupby("trajectory_id", sort=False).cumcount().astype("Int64")
    )

    source_start = df["timestamp_s"].min()
    source_end = df["timestamp_s"].max()
    summary = (
        df.groupby("trajectory_id", sort=False)
        .agg(
            icao24=("icao24", "first"),
            start_time_s=("timestamp_s", "min"),
            end_time_s=("timestamp_s", "max"),
            point_count=("timestamp_s", "size"),
            median_interval_s=("delta_time_s", "median"),
        )
        .reset_index()
    )
    summary["duration_s"] = summary["end_time_s"] - summary["start_time_s"]
    summary["is_short"] = summary["point_count"] < config.minimum_points
    summary["touches_source_start"] = (
        summary["start_time_s"] - source_start
    ) <= config.boundary_tolerance_s
    summary["touches_source_end"] = (
        source_end - summary["end_time_s"]
    ) <= config.boundary_tolerance_s

    metadata = summary.set_index("trajectory_id")[
        ["point_count", "is_short", "touches_source_start", "touches_source_end"]
    ]
    df = df.join(metadata, on="trajectory_id")
    return df.reset_index(drop=True), summary


def _preferred_altitude_m(frame: pd.DataFrame) -> pd.Series:
    if "model_altitude_m" in frame:
        return pd.to_numeric(frame["model_altitude_m"], errors="coerce")
    if "baro_altitude_m" in frame:
        altitude = pd.to_numeric(frame["baro_altitude_m"], errors="coerce")
        if "geo_altitude_m" in frame:
            return altitude.combine_first(
                pd.to_numeric(frame["geo_altitude_m"], errors="coerce")
            )
        return altitude
    if "geo_altitude_m" in frame:
        return pd.to_numeric(frame["geo_altitude_m"], errors="coerce")
    return pd.Series(np.nan, index=frame.index, dtype=float)


def _haversine_m(
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> np.ndarray:
    radius_m = 6_371_008.8
    lat1_rad = np.deg2rad(lat1.astype(float))
    lon1_rad = np.deg2rad(lon1.astype(float))
    lat2_rad = np.deg2rad(lat2.astype(float))
    lon2_rad = np.deg2rad(lon2.astype(float))
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
    )
    return 2 * radius_m * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
