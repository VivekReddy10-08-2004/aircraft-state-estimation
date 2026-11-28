"""Deterministic simulation of delayed, missing, and irregular telemetry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DegradationConfig:
    """Parameters for one reproducible telemetry-degradation scenario."""

    fixed_delay_s: float = 0.0
    stochastic_delay_mean_s: float = 0.0
    stochastic_delay_std_s: float = 0.0
    packet_loss_probability: float = 0.0
    burst_start_probability: float = 0.0
    burst_length: int = 0
    irregular_sampling_probability: float = 0.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        nonnegative = {
            "fixed_delay_s": self.fixed_delay_s,
            "stochastic_delay_mean_s": self.stochastic_delay_mean_s,
            "stochastic_delay_std_s": self.stochastic_delay_std_s,
        }
        for name, value in nonnegative.items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        probabilities = {
            "packet_loss_probability": self.packet_loss_probability,
            "burst_start_probability": self.burst_start_probability,
            "irregular_sampling_probability": self.irregular_sampling_probability,
        }
        for name, value in probabilities.items():
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if isinstance(self.burst_length, bool) or self.burst_length < 0:
            raise ValueError("burst_length must be a nonnegative integer")
        if self.burst_start_probability > 0 and self.burst_length == 0:
            raise ValueError("burst_length must be positive when bursts are enabled")


def simulate_telemetry_degradation(
    frame: pd.DataFrame,
    *,
    config: DegradationConfig | None = None,
) -> pd.DataFrame:
    """Attach a seeded arrival schedule without altering event-time truth."""
    config = config or DegradationConfig()
    required = {"trajectory_id", "icao24", "timestamp_s"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing degradation columns: {sorted(missing)}")
    if frame["timestamp_s"].isna().any():
        raise ValueError("timestamp_s must be complete before degradation")

    result = frame.copy()
    result["event_time_s"] = pd.to_numeric(
        result["timestamp_s"], errors="raise"
    ).astype(float)
    rng = np.random.default_rng(config.random_seed)
    stochastic = np.zeros(len(result), dtype=float)
    if config.stochastic_delay_mean_s or config.stochastic_delay_std_s:
        stochastic = rng.normal(
            config.stochastic_delay_mean_s,
            config.stochastic_delay_std_s,
            size=len(result),
        ).clip(min=0.0)
    delay = config.fixed_delay_s + stochastic

    independent_loss = rng.random(len(result)) < config.packet_loss_probability
    irregular_loss = (
        rng.random(len(result)) < config.irregular_sampling_probability
    )
    burst_loss = _burst_loss_mask(result, config=config, rng=rng)
    dropped = independent_loss | irregular_loss | burst_loss

    result["simulated_delay_s"] = delay
    result["arrival_time_s"] = result["event_time_s"] + delay
    result.loc[dropped, "arrival_time_s"] = np.nan
    result["flag_packet_loss"] = independent_loss
    result["flag_burst_loss"] = burst_loss
    result["flag_irregular_sampling"] = irregular_loss
    result["is_dropped"] = dropped
    result["degradation_scenario_id"] = degradation_scenario_id(config)
    return result


def available_observations(
    degraded: pd.DataFrame,
    *,
    evaluation_time_s: float,
) -> pd.DataFrame:
    """Return only observations causally available at an evaluation time."""
    required = {"arrival_time_s", "event_time_s", "is_dropped"}
    missing = required - set(degraded.columns)
    if missing:
        raise ValueError(f"Frame is not degraded; missing: {sorted(missing)}")
    available = degraded.loc[
        ~degraded["is_dropped"]
        & degraded["arrival_time_s"].le(evaluation_time_s)
        & degraded["event_time_s"].le(evaluation_time_s)
    ].copy()
    return available.sort_values(
        ["arrival_time_s", "event_time_s"], kind="stable"
    ).reset_index(drop=True)


def degradation_scenario_id(config: DegradationConfig) -> str:
    """Return a stable short identifier for a fully resolved configuration."""
    encoded = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def _burst_loss_mask(
    frame: pd.DataFrame,
    *,
    config: DegradationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = np.zeros(len(frame), dtype=bool)
    if not config.burst_start_probability:
        return mask

    positions = pd.Series(np.arange(len(frame)), index=frame.index)
    for _, group in frame.groupby("trajectory_id", sort=False):
        remaining = 0
        for original_index in group.sort_values("timestamp_s", kind="stable").index:
            position = int(positions.loc[original_index])
            if remaining == 0 and rng.random() < config.burst_start_probability:
                remaining = config.burst_length
            if remaining:
                mask[position] = True
                remaining -= 1
    return mask
