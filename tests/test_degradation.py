from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aircraft_state_estimation.data import (
    DegradationConfig,
    attach_degradation_schedule,
    available_observations,
    build_accepted_input_stream,
    degradation_input_identity,
    degradation_schedule_sha256,
    load_degradation_schedule,
    save_degradation_schedule,
    simulate_telemetry_degradation,
)


def telemetry() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trajectory_id": ["track-1"] * 8,
            "icao24": ["abc123"] * 8,
            "timestamp_s": np.arange(0, 80, 10, dtype=float),
            "east_m": np.arange(0, 800, 100, dtype=float),
        }
    )


def test_fixed_delay_preserves_event_time_and_controls_availability() -> None:
    degraded = simulate_telemetry_degradation(
        telemetry(),
        config=DegradationConfig(fixed_delay_s=5),
    )

    assert degraded["timestamp_s"].equals(telemetry()["timestamp_s"])
    assert degraded["event_time_s"].equals(telemetry()["timestamp_s"])
    assert np.allclose(degraded["arrival_time_s"], degraded["event_time_s"] + 5)
    available = available_observations(degraded, evaluation_time_s=24)
    assert available["event_time_s"].tolist() == [0.0, 10.0]
    assert available["arrival_time_s"].le(24).all()


def test_degradation_is_reproducible_for_the_same_seed() -> None:
    config = DegradationConfig(
        stochastic_delay_mean_s=3,
        stochastic_delay_std_s=2,
        packet_loss_probability=0.25,
        random_seed=7,
    )

    first = simulate_telemetry_degradation(telemetry(), config=config)
    second = simulate_telemetry_degradation(telemetry(), config=config)

    pd.testing.assert_frame_equal(first, second)
    assert first["degradation_scenario_id"].nunique() == 1


def test_dropped_packets_never_become_available() -> None:
    degraded = simulate_telemetry_degradation(
        telemetry(),
        config=DegradationConfig(packet_loss_probability=1),
    )

    assert degraded["is_dropped"].all()
    assert degraded["arrival_time_s"].isna().all()
    assert available_observations(degraded, evaluation_time_s=1_000).empty


def test_burst_loss_marks_consecutive_observations() -> None:
    degraded = simulate_telemetry_degradation(
        telemetry(),
        config=DegradationConfig(
            burst_start_probability=1,
            burst_length=3,
            random_seed=1,
        ),
    )

    assert degraded["flag_burst_loss"].tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    ]


def test_late_older_event_is_skipped_from_accepted_input_stream() -> None:
    degraded = simulate_telemetry_degradation(telemetry())
    degraded.loc[1, "arrival_time_s"] = 25.0
    degraded.loc[2, "arrival_time_s"] = 20.0

    accepted = build_accepted_input_stream(degraded)

    assert accepted.loc[2, "is_accepted_input"]
    assert not accepted.loc[1, "is_accepted_input"]
    assert accepted.loc[1, "flag_skipped_late_observation"]


def test_accepted_stream_is_reused_after_marking() -> None:
    accepted = build_accepted_input_stream(simulate_telemetry_degradation(telemetry()))

    assert build_accepted_input_stream(accepted) is accepted


def test_schedule_hash_is_canonical_and_round_trips(tmp_path) -> None:
    truth = telemetry().assign(
        north_m=lambda value: value["east_m"] / 2,
        up_m=1000.0,
        velocity_east_mps=10.0,
        velocity_north_mps=5.0,
        velocity_up_mps=0.0,
    )
    degraded = simulate_telemetry_degradation(
        truth,
        config=DegradationConfig(packet_loss_probability=0.2, random_seed=9),
    )
    identity = degradation_input_identity(degraded)
    first_hash = degradation_schedule_sha256(degraded)
    shuffled_hash = degradation_schedule_sha256(degraded.sample(frac=1, random_state=3))
    config = DegradationConfig(packet_loss_probability=0.2, random_seed=9)

    manifest = save_degradation_schedule(
        degraded,
        tmp_path,
        config=config,
        input_dataset_identity=identity,
        schedule_role="evaluation",
    )
    schedule, loaded_manifest = load_degradation_schedule(
        tmp_path,
        expected_input_dataset_identity=identity,
    )
    attached = attach_degradation_schedule(
        degraded.drop(
            columns=[
                "arrival_time_s",
                "simulated_delay_s",
                "is_dropped",
                "flag_packet_loss",
                "flag_burst_loss",
                "flag_irregular_sampling",
                "degradation_scenario_id",
            ]
        ),
        schedule,
        scenario_id=manifest["scenario_id"],
    )

    assert first_hash == shuffled_hash == manifest["sha256"]
    assert loaded_manifest == manifest
    assert len(attached) == len(truth)


def test_schedule_hash_changes_when_one_value_changes() -> None:
    degraded = simulate_telemetry_degradation(telemetry())
    changed = degraded.copy()
    changed.loc[0, "arrival_time_s"] += 1

    assert degradation_schedule_sha256(changed) != degradation_schedule_sha256(degraded)


@pytest.mark.parametrize(
    "config",
    [
        DegradationConfig,
        lambda: DegradationConfig(fixed_delay_s=-1),
        lambda: DegradationConfig(packet_loss_probability=1.1),
        lambda: DegradationConfig(burst_start_probability=0.1, burst_length=0),
    ],
)
def test_invalid_degradation_configuration_raises(config: object) -> None:
    if config is DegradationConfig:
        assert DegradationConfig().fixed_delay_s == 0
        return
    with pytest.raises(ValueError):
        config()  # type: ignore[operator]
