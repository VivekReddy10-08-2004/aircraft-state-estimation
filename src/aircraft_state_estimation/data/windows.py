"""Fixed-length trajectory windows for later sequence models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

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
            raise ValueError(
                "prediction horizon must be divisible by sample interval"
            )
        return self.prediction_horizon_seconds // self.sample_interval_seconds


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
            np.stack(feature_batches) if feature_batches else np.empty(feature_shape)
        ),
        targets=np.stack(target_batches) if target_batches else np.empty(target_shape),
        metadata=pd.DataFrame(metadata),
        feature_names=feature_columns,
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
