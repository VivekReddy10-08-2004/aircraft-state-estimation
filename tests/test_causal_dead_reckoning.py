from __future__ import annotations

import numpy as np
import pandas as pd

from aircraft_state_estimation.data import (
    DegradationConfig,
    simulate_telemetry_degradation,
)
from aircraft_state_estimation.models import predict_causal_dead_reckoning


def projected_track() -> pd.DataFrame:
    time = np.arange(4, dtype=float) * 10
    return pd.DataFrame(
        {
            "trajectory_id": ["track-1"] * len(time),
            "icao24": ["abc123"] * len(time),
            "partition": ["test"] * len(time),
            "timestamp_s": time,
            "east_m": time * 10,
            "north_m": time * 5,
            "up_m": 1000 + time,
            "velocity_east_mps": [10.0] * len(time),
            "velocity_north_mps": [5.0] * len(time),
            "velocity_up_mps": [1.0] * len(time),
        }
    )


def test_zero_delay_predicts_each_current_truth_state() -> None:
    degraded = simulate_telemetry_degradation(projected_track())

    predictions = predict_causal_dead_reckoning(degraded)

    assert len(predictions) == len(degraded)
    assert predictions["prediction_horizon_s"].eq(0).all()
    for name in ("east_m", "north_m", "up_m"):
        assert np.allclose(
            predictions[f"predicted_{name}"], predictions[f"true_{name}"]
        )


def test_skipped_late_observation_does_not_replace_newer_state() -> None:
    degraded = simulate_telemetry_degradation(projected_track())
    degraded.loc[1, "arrival_time_s"] = 25.0
    degraded.loc[2, "arrival_time_s"] = 20.0
    degraded.loc[3, "arrival_time_s"] = 40.0

    predictions = predict_causal_dead_reckoning(degraded)
    at_thirty = predictions.loc[predictions["target_time_s"].eq(30)].iloc[0]

    assert at_thirty["observation_time_s"] == 20.0
    assert at_thirty["prediction_horizon_s"] == 10.0


def test_no_arrived_observation_produces_no_prediction() -> None:
    degraded = simulate_telemetry_degradation(
        projected_track(), config=DegradationConfig(packet_loss_probability=1)
    )

    assert predict_causal_dead_reckoning(degraded).empty
