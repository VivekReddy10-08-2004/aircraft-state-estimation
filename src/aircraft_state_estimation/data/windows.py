"""Fixed-length trajectory windows for later sequence models."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .degradation import build_accepted_input_stream

DEFAULT_FEATURES = (
    "east_m",
    "north_m",
    "up_m",
    "velocity_east_mps",
    "velocity_north_mps",
    "velocity_up_mps",
    "contact_age_s",
    "position_age_s",
)
DEFAULT_TARGETS = (
    "east_m",
    "north_m",
    "up_m",
    "velocity_east_mps",
    "velocity_north_mps",
    "velocity_up_mps",
)
CAUSAL_STATE_FEATURES = DEFAULT_TARGETS
CAUSAL_CONTEXT_FEATURES = (
    "telemetry_age_s",
    "simulated_delay_s",
    "missing_indicator",
)


@dataclass(frozen=True)
class WindowConfig:
    history_seconds: int = 120
    prediction_horizon_seconds: int = 10
    sample_interval_seconds: int = 10
    interval_tolerance_seconds: float = 1.0

    @property
    def history_steps(self) -> int:
        if self.history_seconds % self.sample_interval_seconds:
            raise ValueError("history_seconds must be divisible by sample interval")
        return self.history_seconds // self.sample_interval_seconds

    @property
    def horizon_steps(self) -> int:
        if self.prediction_horizon_seconds % self.sample_interval_seconds:
            raise ValueError("prediction horizon must be divisible by sample interval")
        return self.prediction_horizon_seconds // self.sample_interval_seconds


@dataclass(frozen=True)
class CausalWindowConfig:
    """Shape constraints for real-time windows built from arrival schedules."""

    history_steps: int = 12
    minimum_observations: int = 2

    def __post_init__(self) -> None:
        if self.history_steps <= 0:
            raise ValueError("history_steps must be positive")
        if not 1 <= self.minimum_observations <= self.history_steps:
            raise ValueError("minimum_observations must be between 1 and history_steps")


@dataclass
class WindowDataset:
    features: np.ndarray
    targets: np.ndarray
    metadata: pd.DataFrame
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]


def build_fixed_windows(
    frame: pd.DataFrame,
    *,
    config: WindowConfig | None = None,
    feature_columns: tuple[str, ...] = DEFAULT_FEATURES,
    target_columns: tuple[str, ...] = DEFAULT_TARGETS,
) -> WindowDataset:
    """Create windows without crossing tracks, gaps, or data partitions."""
    config = config or WindowConfig()
    required = {
        "trajectory_id",
        "icao24",
        "timestamp_s",
        "partition",
        *feature_columns,
        *target_columns,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing window columns: {sorted(missing)}")

    history_steps = config.history_steps
    horizon_steps = config.horizon_steps
    feature_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    metadata: list[dict[str, object]] = []

    for trajectory_id, group in frame.groupby("trajectory_id", sort=False):
        group = group.sort_values("timestamp_s", kind="stable").reset_index(drop=True)
        timestamps = group["timestamp_s"].to_numpy(dtype=float)
        features = group[list(feature_columns)].to_numpy(dtype=np.float64)
        targets = group[list(target_columns)].to_numpy(dtype=np.float64)
        last_start = len(group) - history_steps - horizon_steps
        for start in range(max(last_start + 1, 0)):
            history_end = start + history_steps
            target_index = history_end - 1 + horizon_steps
            span_times = timestamps[start : target_index + 1]
            expected = config.sample_interval_seconds
            if not np.all(
                np.abs(np.diff(span_times) - expected)
                <= config.interval_tolerance_seconds
            ):
                continue
            feature_window = features[start:history_end]
            target = targets[target_index]
            if np.isnan(feature_window).any() or np.isnan(target).any():
                continue
            feature_batches.append(feature_window)
            target_batches.append(target)
            metadata.append(
                {
                    "trajectory_id": trajectory_id,
                    "icao24": group.loc[0, "icao24"],
                    "partition": group.loc[0, "partition"],
                    "window_start_s": timestamps[start],
                    "observation_time_s": timestamps[history_end - 1],
                    "target_time_s": timestamps[target_index],
                    "prediction_horizon_s": config.prediction_horizon_seconds,
                }
            )

    feature_shape = (0, history_steps, len(feature_columns))
    target_shape = (0, len(target_columns))
    return WindowDataset(
        features=(
            np.stack(feature_batches)
            if feature_batches
            else np.empty(feature_shape, dtype=np.float32)
        ),
        targets=np.stack(target_batches) if target_batches else np.empty(target_shape),
        metadata=pd.DataFrame(metadata),
        feature_names=feature_columns,
        target_names=target_columns,
    )


def build_causal_sequence_windows(
    degraded: pd.DataFrame,
    *,
    config: CausalWindowConfig | None = None,
    state_columns: tuple[str, ...] = CAUSAL_STATE_FEATURES,
    target_columns: tuple[str, ...] = DEFAULT_TARGETS,
    maximum_windows_per_partition: dict[str, int] | None = None,
    random_seed: int = 42,
) -> WindowDataset:
    """Build relative-state windows with dead-reckoning correction targets."""
    config = config or CausalWindowConfig()
    if state_columns != CAUSAL_STATE_FEATURES or target_columns != DEFAULT_TARGETS:
        raise ValueError("Causal windows require the shared six-state ordering")
    required = {
        "trajectory_id",
        "icao24",
        "partition",
        "event_time_s",
        "arrival_time_s",
        "simulated_delay_s",
        "is_dropped",
        "degradation_scenario_id",
        *state_columns,
        *target_columns,
    }
    missing = required - set(degraded.columns)
    if missing:
        raise ValueError(f"Missing causal-window columns: {sorted(missing)}")

    feature_names = (*state_columns, *CAUSAL_CONTEXT_FEATURES)
    metadata_columns = (
        "trajectory_id",
        "icao24",
        "partition",
        "observation_time_s",
        "target_time_s",
        "prediction_horizon_s",
        "degradation_scenario_id",
        "target_is_dropped",
        *(f"baseline_{name}" for name in target_columns),
    )
    limits = maximum_windows_per_partition
    if limits is not None:
        if not limits or any(
            isinstance(count, bool) or not isinstance(count, int) or count <= 0
            for count in limits.values()
        ):
            raise ValueError("maximum windows per partition must be positive integers")
        offsets: dict[str, int] = {}
        capacity = 0
        for partition, count in limits.items():
            offsets[partition] = capacity
            capacity += count
        seen = {partition: 0 for partition in limits}
        filled = {partition: 0 for partition in limits}
        rng = np.random.default_rng(random_seed)
        sampled_metadata: list[dict[str, object] | None] = [None] * capacity
    else:
        capacity = len(degraded)
        offsets = {}
        seen = {}
        filled = {}
        rng = None
        sampled_metadata = []
    feature_values = np.zeros(
        (capacity, config.history_steps, len(feature_names)), dtype=np.float32
    )
    feature_values[:, :, -1] = 1.0
    target_values = np.empty((capacity, len(target_columns)), dtype=np.float32)
    metadata: list[dict[str, object]] = []
    window_index = 0

    accepted_frame = build_accepted_input_stream(degraded)
    for trajectory_id, group in accepted_frame.groupby("trajectory_id", sort=False):
        truth = group.sort_values("event_time_s", kind="stable")
        retained = (
            group.loc[group["is_accepted_input"]]
            .dropna(subset=["arrival_time_s", *state_columns])
            .sort_values(["arrival_time_s", "event_time_s"], kind="stable")
            .reset_index(drop=True)
        )
        retained_states = retained[list(state_columns)].to_numpy(dtype=np.float32)
        retained_event_times = retained["event_time_s"].to_numpy(dtype=float)
        retained_arrival_times = retained["arrival_time_s"].to_numpy(dtype=float)
        retained_delays = retained["simulated_delay_s"].to_numpy(dtype=np.float32)
        arrival_index = 0
        available: deque[int] = deque(maxlen=config.history_steps)
        for target in truth.itertuples(index=False):
            target_time = float(target.event_time_s)
            while (
                arrival_index < len(retained)
                and retained_arrival_times[arrival_index] <= target_time
            ):
                if retained_event_times[arrival_index] > target_time:
                    raise ValueError("An observation arrived before its event time")
                available.append(arrival_index)
                arrival_index += 1
            if len(available) < config.minimum_observations:
                continue
            target_state = np.asarray(
                [getattr(target, column) for column in target_columns],
                dtype=np.float32,
            )
            if np.isnan(target_state).any():
                continue
            partition = str(target.partition)
            if limits is None:
                slot = window_index
            else:
                if partition not in limits:
                    continue
                seen[partition] += 1
                limit = limits[partition]
                if filled[partition] < limit:
                    slot = offsets[partition] + filled[partition]
                    filled[partition] += 1
                else:
                    assert rng is not None
                    replacement = int(rng.integers(0, seen[partition]))
                    if replacement >= limit:
                        continue
                    slot = offsets[partition] + replacement
                feature_values[slot] = 0.0
                feature_values[slot, :, -1] = 1.0
            selected = np.fromiter(available, dtype=np.int64)
            start = config.history_steps - len(selected)
            selected_states = retained_states[selected].copy()
            latest_state = selected_states[-1].copy()
            selected_states[:, :3] -= latest_state[:3]
            feature_values[slot, start:, : len(state_columns)] = selected_states
            feature_values[slot, start:, len(state_columns)] = (
                target_time - retained_event_times[selected]
            )
            feature_values[slot, start:, len(state_columns) + 1] = retained_delays[
                selected
            ]
            feature_values[slot, start:, len(state_columns) + 2] = 0.0

            latest_event_time = float(retained_event_times[selected[-1]])
            horizon = target_time - latest_event_time
            baseline_state = latest_state.copy()
            baseline_state[:3] += latest_state[3:] * horizon
            target_values[slot] = target_state - baseline_state
            metadata_row = {
                "trajectory_id": trajectory_id,
                "icao24": target.icao24,
                "partition": target.partition,
                "observation_time_s": latest_event_time,
                "target_time_s": target_time,
                "prediction_horizon_s": horizon,
                "degradation_scenario_id": target.degradation_scenario_id,
                "target_is_dropped": bool(target.is_dropped),
            }
            metadata_row.update(
                {
                    f"baseline_{name}": float(baseline_state[index])
                    for index, name in enumerate(target_columns)
                }
            )
            if limits is None:
                metadata.append(metadata_row)
                window_index += 1
            else:
                sampled_metadata[slot] = metadata_row

    if limits is not None:
        insufficient = {
            partition: {"available": filled[partition], "required": limit}
            for partition, limit in limits.items()
            if filled[partition] < limit
        }
        if insufficient:
            raise ValueError(f"Insufficient causal windows: {insufficient}")
        metadata = [row for row in sampled_metadata if row is not None]
        window_index = capacity

    return WindowDataset(
        features=feature_values[:window_index],
        targets=target_values[:window_index],
        metadata=pd.DataFrame(metadata, columns=metadata_columns),
        feature_names=feature_names,
        target_names=target_columns,
    )


def save_window_dataset(dataset: WindowDataset, output_prefix: str) -> None:
    """Save numeric tensors as compressed NPZ and searchable metadata as Parquet."""
    np.savez_compressed(
        f"{output_prefix}.npz",
        features=dataset.features,
        targets=dataset.targets,
        feature_names=np.array(dataset.feature_names),
        target_names=np.array(dataset.target_names),
    )
    dataset.metadata.to_parquet(f"{output_prefix}.metadata.parquet", index=False)
