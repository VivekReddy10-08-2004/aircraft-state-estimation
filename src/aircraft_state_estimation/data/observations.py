"""Build position-update observations without crossing trajectory boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .trajectories import (
    TrajectoryConfig,
    _haversine_m,
    _preferred_altitude_m,
    construct_trajectories,
)


@dataclass(frozen=True)
class ObservationConstructionReport:
    """Counts describing the deterministic observation-reduction process."""

    input_rows: int
    preliminary_trajectory_count: int
    missing_position_time_rows: int
    backward_position_time_rows: int
    repeated_position_rows: int
    reduced_rows: int
    final_trajectory_count: int
    short_final_trajectory_count: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def construct_position_observations(
    cleaned: pd.DataFrame,
    *,
    config: TrajectoryConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, ObservationConstructionReport]:
    """Segment, reduce repeated positions, and segment again by event time.

    Preliminary segmentation uses source ``timestamp_s`` gaps only. Repeated
    position updates are then removed independently inside each preliminary
    trajectory. Final segmentation uses ``last_position_update_s`` as the
    event time, applies position and altitude jump checks, and cannot merge
    preliminary trajectories.
    """
    config = config or TrajectoryConfig()
    required = {
        "icao24",
        "timestamp_s",
        "last_position_update_s",
        "latitude_deg",
        "longitude_deg",
    }
    missing = required - set(cleaned.columns)
    if missing:
        raise ValueError(f"Missing observation columns: {sorted(missing)}")

    preliminary, preliminary_summary = construct_trajectories(
        cleaned,
        config=config,
        apply_jump_checks=False,
    )
    preliminary = preliminary.rename(
        columns={
            "trajectory_id": "preliminary_trajectory_id",
            "trajectory_number": "preliminary_trajectory_number",
            "sequence_index": "preliminary_sequence_index",
            "delta_time_s": "preliminary_delta_time_s",
            "step_distance_m": "preliminary_step_distance_m",
            "implied_ground_speed_mps": "preliminary_implied_ground_speed_mps",
            "implied_vertical_speed_mps": "preliminary_implied_vertical_speed_mps",
            "segment_break_time_gap": "preliminary_break_time_gap",
            "segment_break_position_jump": "preliminary_break_position_jump",
            "segment_break_altitude_jump": "preliminary_break_altitude_jump",
            "segment_break_nonpositive_time": "preliminary_break_nonpositive_time",
            "point_count": "preliminary_point_count",
            "is_short": "preliminary_is_short",
            "touches_source_start": "preliminary_touches_source_start",
            "touches_source_end": "preliminary_touches_source_end",
        }
    )
    preliminary = preliminary.sort_values(
        ["preliminary_trajectory_id", "timestamp_s"], kind="stable"
    ).copy()
    position_time = pd.to_numeric(
        preliminary["last_position_update_s"], errors="coerce"
    )
    preliminary["flag_missing_position_event_time"] = position_time.isna()

    grouped_position_time = position_time.groupby(
        preliminary["preliminary_trajectory_id"], sort=False
    )
    previous_maximum = grouped_position_time.transform(
        lambda values: values.cummax().shift()
    )
    preliminary["flag_backward_position_event_time"] = position_time.lt(
        previous_maximum
    ).fillna(False)
    valid = ~(
        preliminary["flag_missing_position_event_time"]
        | preliminary["flag_backward_position_event_time"]
    )
    candidates = preliminary.loc[valid].copy()
    candidates["event_time_s"] = pd.to_numeric(
        candidates["last_position_update_s"], errors="raise"
    ).astype(float)

    previous_event_time = candidates.groupby("preliminary_trajectory_id", sort=False)[
        "event_time_s"
    ].shift()
    candidates["flag_repeated_position_event_time"] = candidates["event_time_s"].eq(
        previous_event_time
    )
    reduced = candidates.loc[~candidates["flag_repeated_position_event_time"]].copy()

    observations, summary = _construct_final_trajectories(reduced, config=config)
    report = ObservationConstructionReport(
        input_rows=len(cleaned),
        preliminary_trajectory_count=len(preliminary_summary),
        missing_position_time_rows=int(
            preliminary["flag_missing_position_event_time"].sum()
        ),
        backward_position_time_rows=int(
            preliminary["flag_backward_position_event_time"].sum()
        ),
        repeated_position_rows=int(
            candidates["flag_repeated_position_event_time"].sum()
        ),
        reduced_rows=len(observations),
        final_trajectory_count=len(summary),
        short_final_trajectory_count=int(summary["is_short"].sum()),
    )
    return observations, summary, report


def _construct_final_trajectories(
    reduced: pd.DataFrame,
    *,
    config: TrajectoryConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if reduced.empty:
        empty = reduced.copy()
        for column in (
            "delta_time_s",
            "step_distance_m",
            "implied_ground_speed_mps",
            "implied_vertical_speed_mps",
            "trajectory_number",
            "trajectory_id",
            "sequence_index",
            "point_count",
            "is_short",
            "touches_source_start",
            "touches_source_end",
        ):
            empty[column] = pd.Series(dtype="object")
        return empty, pd.DataFrame(
            columns=[
                "trajectory_id",
                "icao24",
                "preliminary_trajectory_id",
                "start_time_s",
                "end_time_s",
                "point_count",
                "median_interval_s",
                "duration_s",
                "is_short",
                "touches_source_start",
                "touches_source_end",
            ]
        )

    df = reduced.sort_values(
        ["preliminary_trajectory_id", "event_time_s"], kind="stable"
    ).copy()
    grouped = df.groupby("preliminary_trajectory_id", sort=False)
    df["delta_time_s"] = grouped["event_time_s"].diff().astype("Float64")
    previous_latitude = grouped["latitude_deg"].shift()
    previous_longitude = grouped["longitude_deg"].shift()
    df["step_distance_m"] = pd.Series(
        _haversine_m(
            previous_latitude,
            previous_longitude,
            df["latitude_deg"],
            df["longitude_deg"],
        ),
        index=df.index,
        dtype="Float64",
    )
    positive_time = df["delta_time_s"].gt(0)
    df["implied_ground_speed_mps"] = (
        df["step_distance_m"] / df["delta_time_s"].where(positive_time)
    ).astype("Float64")
    altitude = _preferred_altitude_m(df)
    previous_altitude = altitude.groupby(
        df["preliminary_trajectory_id"], sort=False
    ).shift()
    df["implied_vertical_speed_mps"] = (
        (altitude - previous_altitude).abs() / df["delta_time_s"].where(positive_time)
    ).astype("Float64")

    first = grouped.cumcount().eq(0)
    nonpositive_time = df["delta_time_s"].le(0).fillna(False)
    time_gap = df["delta_time_s"].gt(config.maximum_gap_s).fillna(False)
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
    df["segment_break_time_gap"] = time_gap
    df["segment_break_position_jump"] = position_jump
    df["segment_break_altitude_jump"] = altitude_jump
    df["segment_break_nonpositive_time"] = nonpositive_time
    new_segment = first | nonpositive_time | time_gap | position_jump | altitude_jump
    final_number = (
        new_segment.groupby(df["preliminary_trajectory_id"], sort=False).cumsum() - 1
    )
    df["trajectory_number"] = final_number.astype("Int64")
    df["trajectory_id"] = (
        df["preliminary_trajectory_id"].astype("string")
        + ":f"
        + df["trajectory_number"].astype("string").str.zfill(4)
    )
    df["sequence_index"] = (
        df.groupby("trajectory_id", sort=False).cumcount().astype("Int64")
    )

    preliminary_start = grouped["event_time_s"].transform("min")
    preliminary_end = grouped["event_time_s"].transform("max")
    df["_preliminary_start_s"] = preliminary_start
    df["_preliminary_end_s"] = preliminary_end
    summary = (
        df.groupby("trajectory_id", sort=False)
        .agg(
            icao24=("icao24", "first"),
            preliminary_trajectory_id=("preliminary_trajectory_id", "first"),
            start_time_s=("event_time_s", "min"),
            end_time_s=("event_time_s", "max"),
            point_count=("event_time_s", "size"),
            median_interval_s=("delta_time_s", "median"),
            preliminary_start_s=("_preliminary_start_s", "first"),
            preliminary_end_s=("_preliminary_end_s", "first"),
        )
        .reset_index()
    )
    summary["duration_s"] = summary["end_time_s"] - summary["start_time_s"]
    summary["is_short"] = summary["point_count"] < config.minimum_points
    summary["touches_source_start"] = (
        summary["start_time_s"] - summary["preliminary_start_s"]
    ) <= config.boundary_tolerance_s
    summary["touches_source_end"] = (
        summary["preliminary_end_s"] - summary["end_time_s"]
    ) <= config.boundary_tolerance_s
    summary = summary.drop(columns=["preliminary_start_s", "preliminary_end_s"])

    metadata = summary.set_index("trajectory_id")[
        ["point_count", "is_short", "touches_source_start", "touches_source_end"]
    ]
    df = df.drop(columns=["_preliminary_start_s", "_preliminary_end_s"])
    df = df.join(metadata, on="trajectory_id")
    return df.reset_index(drop=True), summary
