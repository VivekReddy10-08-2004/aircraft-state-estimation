from __future__ import annotations

import numpy as np
import pandas as pd

from aircraft_state_estimation.data import (
    SplitConfig,
    TrajectoryConfig,
    WindowConfig,
    add_local_enu_coordinates,
    build_fixed_windows,
    construct_position_observations,
    construct_trajectories,
    create_split_manifest,
)
from aircraft_state_estimation.evaluation import add_error_columns, summarize_errors
from aircraft_state_estimation.models import predict_dead_reckoning


def straight_tracks() -> pd.DataFrame:
    rows = []
    for aircraft_index, icao24 in enumerate(("abc123", "def456", "987abc")):
        for index in range(8):
            rows.append(
                {
                    "icao24": icao24,
                    "timestamp_s": float(index * 10),
                    "latitude_deg": 44.0 + aircraft_index * 0.1 + index * 0.0009,
                    "longitude_deg": -68.0,
                    "baro_altitude_m": 1000.0 + index * 10,
                    "ground_speed_mps": 10.0,
                    "heading_deg": 0.0,
                    "vertical_rate_mps": 1.0,
                    "contact_age_s": 1.0,
                    "position_age_s": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_trajectory_segmentation_on_time_gap_and_jump() -> None:
    frame = straight_tracks().loc[lambda value: value["icao24"] == "abc123"].copy()
    frame.loc[4:, "timestamp_s"] += 200

    trajectories, summary = construct_trajectories(
        frame, config=TrajectoryConfig(maximum_gap_s=120, minimum_points=3)
    )

    assert trajectories["trajectory_id"].nunique() == 2
    assert summary["point_count"].tolist() == [4, 4]
    assert trajectories["segment_break_time_gap"].sum() == 1


def test_repeated_positions_use_position_update_time_for_jump_checks() -> None:
    source = pd.DataFrame(
        {
            "icao24": ["abc123"] * 8,
            "timestamp_s": list(range(8)),
            "last_position_update_s": [0, 0, 0, 3, 3, 3, 6, 6],
            "latitude_deg": [40.0] * 3 + [40.00675] * 3 + [40.0135] * 2,
            "longitude_deg": [-73.0] * 8,
            "baro_altitude_m": [1000.0] * 8,
        }
    )

    observations, summary, _ = construct_position_observations(
        source,
        config=TrajectoryConfig(minimum_points=1),
    )

    assert observations["preliminary_break_position_jump"].sum() == 0
    assert observations["segment_break_position_jump"].sum() == 0
    assert len(summary) == 1


def test_real_position_jump_splits_in_final_pass() -> None:
    source = pd.DataFrame(
        {
            "icao24": ["abc123"] * 4,
            "timestamp_s": [0, 1, 2, 3],
            "last_position_update_s": [0, 0, 0, 3],
            "latitude_deg": [40.0, 40.0, 40.0, 40.018],
            "longitude_deg": [-73.0] * 4,
            "baro_altitude_m": [1000.0] * 4,
        }
    )

    observations, summary, _ = construct_position_observations(
        source,
        config=TrajectoryConfig(minimum_points=1),
    )

    assert observations["preliminary_break_position_jump"].sum() == 0
    assert observations["segment_break_position_jump"].sum() == 1
    assert len(summary) == 2


def test_time_gap_still_splits_in_preliminary_pass() -> None:
    source = pd.DataFrame(
        {
            "icao24": ["abc123"] * 4,
            "timestamp_s": [0, 1, 200, 201],
            "last_position_update_s": [0, 1, 200, 201],
            "latitude_deg": [40.0, 40.001, 40.002, 40.003],
            "longitude_deg": [-73.0] * 4,
            "baro_altitude_m": [1000.0] * 4,
        }
    )

    observations, summary, _ = construct_position_observations(
        source,
        config=TrajectoryConfig(minimum_points=1),
    )

    assert observations["preliminary_break_time_gap"].sum() == 1
    assert observations["preliminary_trajectory_id"].nunique() == 2
    assert len(summary) == 2


def test_trajectory_jump_checks_remain_enabled_by_default() -> None:
    source = pd.DataFrame(
        {
            "icao24": ["abc123", "abc123"],
            "timestamp_s": [0, 1],
            "latitude_deg": [40.0, 40.018],
            "longitude_deg": [-73.0, -73.0],
            "baro_altitude_m": [1000.0, 1000.0],
        }
    )

    trajectories, summary = construct_trajectories(
        source,
        config=TrajectoryConfig(minimum_points=1),
    )

    assert trajectories["segment_break_position_jump"].sum() == 1
    assert len(summary) == 2


def test_enu_coordinates_have_local_origin_and_velocity_convention() -> None:
    trajectories, _ = construct_trajectories(straight_tracks())
    projected = add_local_enu_coordinates(trajectories)
    first = projected.groupby("trajectory_id", sort=False).first()

    assert np.allclose(first["east_m"], 0, atol=1e-6)
    assert np.allclose(first["north_m"], 0, atol=1e-6)
    assert np.allclose(first["up_m"], 0, atol=1e-6)
    # Velocity is expressed in the origin frame, so the 1 m/s climb picks up a
    # ~1e-4 m/s north component from frame tilt over the 700 m track.
    assert np.allclose(projected["velocity_east_mps"], 0, atol=1e-12)
    assert np.allclose(projected["velocity_north_mps"], 10, atol=1e-3)


def test_aircraft_grouped_splits_prevent_leakage() -> None:
    _, summary = construct_trajectories(straight_tracks())
    manifest = create_split_manifest(
        summary,
        config=SplitConfig(
            train_fraction=1 / 3,
            validation_fraction=1 / 3,
            test_fraction=1 / 3,
            random_seed=7,
        ),
    )

    assert manifest.groupby("icao24")["partition"].nunique().max() == 1
    assert set(manifest["partition"]) == {"train", "validation", "test"}


def test_fixed_windows_do_not_cross_time_gaps() -> None:
    trajectories, summary = construct_trajectories(straight_tracks())
    projected = add_local_enu_coordinates(trajectories)
    manifest = create_split_manifest(summary)
    projected = projected.merge(
        manifest[["trajectory_id", "partition"]], on="trajectory_id"
    )
    windows = build_fixed_windows(
        projected,
        config=WindowConfig(
            history_seconds=30,
            prediction_horizon_seconds=10,
            sample_interval_seconds=10,
        ),
    )

    # Each eight-point track yields five 3-step histories with a one-step target.
    assert windows.features.shape == (15, 3, 8)
    assert windows.targets.shape == (15, 6)
    assert len(windows.metadata) == 15


def test_dead_reckoning_predictions_and_metrics() -> None:
    trajectories, summary = construct_trajectories(straight_tracks())
    projected = add_local_enu_coordinates(trajectories)
    manifest = create_split_manifest(summary)
    projected = projected.merge(
        manifest[["trajectory_id", "partition"]], on="trajectory_id"
    )
    predictions = predict_dead_reckoning(projected, horizons_s=(10,))
    predictions = add_error_columns(predictions)
    metrics = summarize_errors(predictions)

    assert len(predictions) == 21
    assert predictions["horizontal_error_m"].notna().all()
    assert metrics["observation_count"].sum() == 21


def test_enu_velocity_shares_the_position_frame_far_from_origin() -> None:
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    step_m = 2_500.0
    step_s = 10.0
    count = 121  # 300 km of level flight on a north-east geodesic
    points = geod.fwd_intermediate(
        -75.0,
        40.0,
        45.0,
        count,
        step_m,
        initial_idx=0,
        terminus_idx=0,
        return_back_azimuth=True,
    )
    longitudes = np.asarray(points.lons)
    latitudes = np.asarray(points.lats)
    headings, _, _ = geod.inv(
        longitudes[:-1],
        latitudes[:-1],
        longitudes[1:],
        latitudes[1:],
        return_back_azimuth=True,
    )
    headings = np.append(headings, headings[-1])
    frame = pd.DataFrame(
        {
            "trajectory_id": "far",
            "timestamp_s": np.arange(count) * step_s,
            "latitude_deg": latitudes,
            "longitude_deg": longitudes,
            "baro_altitude_m": 0.0,
            "ground_speed_mps": step_m / step_s,
            "heading_deg": np.mod(headings, 360.0),
            "vertical_rate_mps": 0.0,
        }
    )

    projected = add_local_enu_coordinates(frame)

    positions = projected[["east_m", "north_m", "up_m"]].to_numpy()
    velocities = projected[
        ["velocity_east_mps", "velocity_north_mps", "velocity_up_mps"]
    ].to_numpy()
    # Central differences approximate the velocity at interior points.
    finite_difference = (positions[2:] - positions[:-2]) / (2 * step_s)
    assert np.abs(finite_difference - velocities[1:-1]).max() < 0.1
    # Far from the origin the tangent plane has tilted by about 2.7 degrees,
    # so level flight must show a clearly negative up-velocity in this frame.
    assert velocities[-1, 2] < -10.0
    assert np.allclose(np.linalg.norm(velocities, axis=1), step_m / step_s)
