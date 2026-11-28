from __future__ import annotations

import numpy as np
import pandas as pd

from aircraft_state_estimation.data import (
    DegradationConfig,
    simulate_telemetry_degradation,
)
from aircraft_state_estimation.evaluation import add_error_columns
from aircraft_state_estimation.models import AircraftEKF, predict_ekf


def straight_track() -> pd.DataFrame:
    time = np.arange(0, 120, 10, dtype=float)
    return pd.DataFrame(
        {
            "trajectory_id": ["track-1"] * len(time),
            "icao24": ["abc123"] * len(time),
            "partition": ["test"] * len(time),
            "timestamp_s": time,
            "east_m": 10 * time,
            "north_m": 5 * time,
            "up_m": 1000 + time,
            "velocity_east_mps": [10.0] * len(time),
            "velocity_north_mps": [5.0] * len(time),
            "velocity_up_mps": [1.0] * len(time),
        }
    )


def test_ekf_tracks_constant_motion_under_fixed_delay() -> None:
    degraded = simulate_telemetry_degradation(
        straight_track(), config=DegradationConfig(fixed_delay_s=15)
    )

    predictions = add_error_columns(predict_ekf(degraded))

    assert len(predictions) == 10
    assert predictions["prediction_horizon_s"].eq(20).all()
    assert predictions["horizontal_error_m"].max() < 1e-6
    assert predictions["vertical_absolute_error_m"].max() < 1e-6


def test_ekf_returns_no_predictions_when_every_packet_is_lost() -> None:
    degraded = simulate_telemetry_degradation(
        straight_track(), config=DegradationConfig(packet_loss_probability=1)
    )

    predictions = predict_ekf(degraded)

    assert predictions.empty


def test_ekf_wraps_heading_residual_across_pi_boundary() -> None:
    initial = np.array([0.0, 0.0, 0.0, 100.0, np.pi - 0.01, 0.0])
    filter_ = AircraftEKF(initial, timestamp_s=0)
    measurement = initial.copy()
    measurement[4] = -np.pi + 0.01

    filter_.update(measurement)

    assert abs(abs(filter_.state[4]) - np.pi) < 0.02
    assert np.isfinite(filter_.covariance).all()
