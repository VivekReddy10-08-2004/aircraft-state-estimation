"""Leakage-resistant train/validation/test partitioning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    random_seed: int = 42

    def validate(self) -> None:
        fractions = self.train_fraction + self.validation_fraction + self.test_fraction
        if not np.isclose(fractions, 1.0):
            raise ValueError(f"Split fractions must sum to 1.0; received {fractions}")
        if min(self.train_fraction, self.validation_fraction, self.test_fraction) < 0:
            raise ValueError("Split fractions cannot be negative")


def create_split_manifest(
    trajectory_summary: pd.DataFrame,
    *,
    config: SplitConfig | None = None,
) -> pd.DataFrame:
    """Assign all trajectories for an aircraft to exactly one partition."""
    config = config or SplitConfig()
    config.validate()
    required = {"trajectory_id", "icao24"}
    missing = required - set(trajectory_summary.columns)
    if missing:
        raise ValueError(f"Missing split columns: {sorted(missing)}")

    aircraft = np.array(sorted(trajectory_summary["icao24"].dropna().unique()))
    rng = np.random.default_rng(config.random_seed)
    rng.shuffle(aircraft)
    train_end = round(len(aircraft) * config.train_fraction)
    validation_end = train_end + round(
        len(aircraft) * config.validation_fraction
    )
    assignment = {
        value: "train" for value in aircraft[:train_end]
    } | {
        value: "validation" for value in aircraft[train_end:validation_end]
    } | {
        value: "test" for value in aircraft[validation_end:]
    }

    manifest = trajectory_summary.copy()
    manifest["partition"] = manifest["icao24"].map(assignment).astype("string")
    manifest["split_group"] = manifest["icao24"]
    manifest["split_seed"] = config.random_seed
    return manifest
