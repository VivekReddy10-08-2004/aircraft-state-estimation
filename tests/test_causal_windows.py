from __future__ import annotations

import numpy as np
import pandas as pd

from aircraft_state_estimation.data import (
    CausalWindowConfig,
    DegradationConfig,
    build_causal_sequence_windows,
    simulate_telemetry_degradation,
)


def projected_track() -> pd.DataFrame:
    time = np.arange(0, 60, 10, dtype=float)
    return pd.DataFrame(
        {
            "trajectory_id": ["track-1"] * len(time),
            "icao24": ["abc123"] * len(time),
            "partition": ["train"] * len(time),
            "timestamp_s": time,
            "east_m": time * 10,
            "north_m": time * 5,
            "up_m": 1000 + time,
            "velocity_east_mps": [10.0] * len(time),
            "velocity_north_mps": [5.0] * len(time),
            "velocity_up_mps": [1.0] * len(time),
        }
    )


def test_causal_windows_never_use_unarrived_observations() -> None:
    degraded = simulate_telemetry_degradation(
        projected_track(), config=DegradationConfig(fixed_delay_s=15)
    )
    windows = build_causal_sequence_windows(
        degraded,
        config=CausalWindowConfig(history_steps=3, minimum_observations=1),
    )

    assert len(windows.metadata) == 4
    assert (
        windows.metadata["observation_time_s"]
        + 15
        <= windows.metadata["target_time_s"]
    ).all()
    assert windows.metadata["prediction_horizon_s"].eq(20).all()


def test_causal_windows_left_pad_and_expose_missingness() -> None:
    degraded = simulate_telemetry_degradation(
        projected_track(), config=DegradationConfig(fixed_delay_s=10)
    )
    windows = build_causal_sequence_windows(
        degraded,
        config=CausalWindowConfig(history_steps=3, minimum_observations=1),
    )

    missing_index = windows.feature_names.index("missing_indicator")
    first_window_missing = windows.features[0, :, missing_index]
    assert first_window_missing.tolist() == [1.0, 1.0, 0.0]
    assert "telemetry_age_s" in windows.feature_names
    assert "simulated_delay_s" in windows.feature_names


def test_dropped_observations_are_not_sequence_inputs() -> None:
    degraded = simulate_telemetry_degradation(
        projected_track(),
        config=DegradationConfig(packet_loss_probability=1),
    )
    windows = build_causal_sequence_windows(
        degraded,
        config=CausalWindowConfig(history_steps=3, minimum_observations=1),
    )

    assert windows.features.shape == (0, 3, 9)
    assert windows.targets.shape == (0, 6)
