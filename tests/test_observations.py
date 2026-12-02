from __future__ import annotations

import pandas as pd

from aircraft_state_estimation.data import (
    TrajectoryConfig,
    construct_position_observations,
)


def frame(
    timestamps: list[float],
    position_times: list[float | None],
    altitudes: list[float] | None = None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "icao24": ["abc123"] * len(timestamps),
            "timestamp_s": timestamps,
            "last_position_update_s": position_times,
            "latitude_deg": [40.0 + index * 0.0001 for index in range(len(timestamps))],
            "longitude_deg": [-73.0] * len(timestamps),
            "baro_altitude_m": altitudes or [1000.0] * len(timestamps),
        }
    )


def test_repeated_positions_are_reduced_after_preliminary_segmentation() -> None:
    source = frame(
        [0, 1, 2, 200, 201, 202],
        [0, 0, 0, 0, 0, 0],
    )

    observations, summary, report = construct_position_observations(
        source,
        config=TrajectoryConfig(maximum_gap_s=120, minimum_points=2),
    )

    assert observations["event_time_s"].tolist() == [0.0, 0.0]
    assert observations["preliminary_trajectory_id"].nunique() == 2
    assert observations["trajectory_id"].nunique() == 2
    assert len(summary) == 2
    assert summary["is_short"].all()
    assert report.repeated_position_rows == 4


def test_backward_and_missing_position_times_are_excluded_and_counted() -> None:
    source = frame(
        [0, 1, 2, 3, 4],
        [0, 2, 1, 3, None],
    )

    observations, _, report = construct_position_observations(source)

    assert observations["event_time_s"].tolist() == [0.0, 2.0, 3.0]
    assert report.backward_position_time_rows == 1
    assert report.missing_position_time_rows == 1


def test_final_segmentation_never_merges_preliminary_trajectories() -> None:
    source = frame(
        [0, 1, 200, 201],
        [0, 1, 2, 3],
    )

    first, _, _ = construct_position_observations(source)
    second, _, _ = construct_position_observations(source)

    assert first["preliminary_trajectory_id"].nunique() == 2
    assert first["trajectory_id"].nunique() == 2
    assert first["trajectory_id"].tolist() == second["trajectory_id"].tolist()


def test_final_segmentation_uses_event_time_gaps() -> None:
    source = frame(
        [0, 1, 2],
        [0, 1, 200],
    )

    observations, summary, _ = construct_position_observations(
        source,
        config=TrajectoryConfig(maximum_gap_s=120, minimum_points=2),
    )

    assert observations["trajectory_id"].nunique() == 2
    assert summary["point_count"].tolist() == [2, 1]
    assert summary["is_short"].tolist() == [False, True]


def test_altitude_spike_starts_a_new_trajectory() -> None:
    source = frame([0, 1, 2], [0, 1, 2], [1000, 1001, 5000])

    observations, summary, _ = construct_position_observations(
        source,
        config=TrajectoryConfig(minimum_points=1),
    )

    assert observations["trajectory_id"].nunique() == 2
    assert observations["preliminary_break_altitude_jump"].sum() == 0
    assert observations["segment_break_altitude_jump"].sum() == 1
    assert summary["point_count"].tolist() == [2, 1]
