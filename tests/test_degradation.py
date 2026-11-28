from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aircraft_state_estimation.data import (
    DegradationConfig,
    available_observations,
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
    assert np.allclose(
        degraded["arrival_time_s"], degraded["event_time_s"] + 5
    )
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
