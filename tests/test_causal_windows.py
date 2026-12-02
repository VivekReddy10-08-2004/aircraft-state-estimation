from __future__ import annotations

import numpy as np
import pandas as pd

from aircraft_state_estimation.data import (
    CausalWindowConfig,
    DegradationConfig,
    build_accepted_input_stream,
    build_causal_sequence_windows,
    simulate_telemetry_degradation,
)
from aircraft_state_estimation.data.windows import WindowDataset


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
        windows.metadata["observation_time_s"] + 15 <= windows.metadata["target_time_s"]
    ).all()
    assert windows.metadata["prediction_horizon_s"].eq(20).all()
    np.testing.assert_allclose(windows.targets, 0)
    np.testing.assert_allclose(windows.features[:, -1, :3], 0)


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


def test_causal_windows_are_invariant_to_trajectory_origin() -> None:
    original = projected_track()
    shifted = original.copy()
    shifted[["east_m", "north_m", "up_m"]] += [300_000, -200_000, 30_000]

    original_windows = build_causal_sequence_windows(
        simulate_telemetry_degradation(original),
        config=CausalWindowConfig(history_steps=3, minimum_observations=2),
    )
    shifted_windows = build_causal_sequence_windows(
        simulate_telemetry_degradation(shifted),
        config=CausalWindowConfig(history_steps=3, minimum_observations=2),
    )

    np.testing.assert_allclose(original_windows.features, shifted_windows.features)
    np.testing.assert_allclose(original_windows.targets, shifted_windows.targets)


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
    assert "partition" in windows.metadata
    assert "baseline_east_m" in windows.metadata


def test_dropped_observation_can_remain_a_window_target() -> None:
    degraded = simulate_telemetry_degradation(projected_track())
    degraded.loc[3, "is_dropped"] = True
    degraded.loc[3, "arrival_time_s"] = np.nan

    windows = build_causal_sequence_windows(
        degraded,
        config=CausalWindowConfig(history_steps=3, minimum_observations=1),
    )

    dropped_target = windows.metadata["target_time_s"].eq(30)
    assert dropped_target.any()
    assert windows.metadata.loc[dropped_target, "target_is_dropped"].all()


def test_single_pass_windows_match_brute_force_reference() -> None:
    degraded = simulate_telemetry_degradation(
        projected_track(),
        config=DegradationConfig(
            stochastic_delay_mean_s=8,
            stochastic_delay_std_s=7,
            packet_loss_probability=0.2,
            random_seed=21,
        ),
    )
    config = CausalWindowConfig(history_steps=3, minimum_observations=1)

    actual = build_causal_sequence_windows(degraded, config=config)
    accepted = build_accepted_input_stream(degraded)
    expected_targets = []
    expected_observations = []
    for target in accepted.sort_values("event_time_s").itertuples(index=False):
        available = accepted.loc[
            accepted["is_accepted_input"]
            & accepted["arrival_time_s"].le(target.event_time_s)
        ].sort_values(["event_time_s", "arrival_time_s"], kind="stable")
        if len(available) < config.minimum_observations:
            continue
        expected_targets.append(target.event_time_s)
        expected_observations.append(available.iloc[-1]["event_time_s"])

    assert actual.metadata["target_time_s"].tolist() == expected_targets
    assert actual.metadata["observation_time_s"].tolist() == expected_observations


def test_training_windows_are_sampled_during_single_pass() -> None:
    train = projected_track()
    validation = projected_track().assign(
        trajectory_id="track-2",
        icao24="def456",
        partition="validation",
    )
    degraded = simulate_telemetry_degradation(
        pd.concat([train, validation], ignore_index=True)
    )
    config = CausalWindowConfig(history_steps=3, minimum_observations=1)
    limits = {"train": 2, "validation": 1}

    def build_sample() -> WindowDataset:
        return build_causal_sequence_windows(
            degraded,
            config=config,
            maximum_windows_per_partition=limits,
            random_seed=9,
        )

    first = build_sample()
    second = build_sample()

    assert first.metadata["partition"].value_counts().to_dict() == {
        "train": 2,
        "validation": 1,
    }
    np.testing.assert_array_equal(first.features, second.features)
    pd.testing.assert_frame_equal(first.metadata, second.metadata)
