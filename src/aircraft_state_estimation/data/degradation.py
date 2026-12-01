"""Deterministic simulation of delayed, missing, and irregular telemetry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEDULE_COLUMNS = (
    "trajectory_id",
    "event_time_s",
    "arrival_time_s",
    "simulated_delay_s",
    "is_dropped",
    "flag_packet_loss",
    "flag_burst_loss",
    "flag_irregular_sampling",
)
SCHEDULE_SCHEMA_VERSION = "1.0.0"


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
    event_source = (
        result["event_time_s"] if "event_time_s" in result else result["timestamp_s"]
    )
    result["event_time_s"] = pd.to_numeric(event_source, errors="raise").astype(float)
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
    irregular_loss = rng.random(len(result)) < config.irregular_sampling_probability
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


def build_accepted_input_stream(degraded: pd.DataFrame) -> pd.DataFrame:
    """Mark the deterministic causal input stream defined by Task 7 D3/D4."""
    required = {
        "trajectory_id",
        "event_time_s",
        "arrival_time_s",
        "is_dropped",
    }
    missing = required - set(degraded.columns)
    if missing:
        raise ValueError(f"Missing accepted-stream columns: {sorted(missing)}")

    marker_columns = {"is_accepted_input", "flag_skipped_late_observation"}
    if marker_columns <= set(degraded.columns):
        return degraded

    result = degraded.copy()
    result["is_accepted_input"] = False
    result["flag_skipped_late_observation"] = False
    candidates = result.loc[
        ~result["is_dropped"] & result["arrival_time_s"].notna()
    ].sort_values(["trajectory_id", "arrival_time_s", "event_time_s"], kind="stable")
    running_maximum = candidates.groupby("trajectory_id", sort=False)[
        "event_time_s"
    ].cummax()
    previous_maximum = running_maximum.groupby(
        candidates["trajectory_id"], sort=False
    ).shift()
    accepted_mask = previous_maximum.isna() | candidates["event_time_s"].gt(
        previous_maximum
    )
    result.loc[candidates.index[accepted_mask], "is_accepted_input"] = True
    result.loc[candidates.index[~accepted_mask], "flag_skipped_late_observation"] = True
    return result


def canonicalize_degradation_schedule(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the persisted schedule with stable ordering and dtypes."""
    missing = set(SCHEDULE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing schedule columns: {sorted(missing)}")
    schedule = frame.loc[:, SCHEDULE_COLUMNS].copy()
    schedule["trajectory_id"] = schedule["trajectory_id"].astype("string")
    for column in ("event_time_s", "arrival_time_s", "simulated_delay_s"):
        schedule[column] = pd.to_numeric(schedule[column], errors="raise").astype(
            "float64"
        )
    for column in SCHEDULE_COLUMNS[4:]:
        schedule[column] = schedule[column].astype(bool)
    schedule = schedule.sort_values(
        ["trajectory_id", "event_time_s"], kind="stable"
    ).reset_index(drop=True)
    duplicated = schedule.duplicated(["trajectory_id", "event_time_s"])
    if duplicated.any():
        raise ValueError(
            "Schedule keys must be unique by trajectory_id and event_time_s"
        )
    return schedule


def degradation_schedule_sha256(frame: pd.DataFrame) -> str:
    """Hash a canonical serialization rather than library-dependent Parquet bytes."""
    schedule = canonicalize_degradation_schedule(frame)
    encoded = schedule.to_csv(
        index=False,
        header=True,
        columns=list(SCHEDULE_COLUMNS),
        float_format="%.17g",
        na_rep="NaN",
        lineterminator="\n",
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def degradation_input_identity(frame: pd.DataFrame) -> str:
    """Hash the ordered truth keys and shared six-state evaluation target."""
    state_columns = (
        "east_m",
        "north_m",
        "up_m",
        "velocity_east_mps",
        "velocity_north_mps",
        "velocity_up_mps",
    )
    required = {"trajectory_id", "event_time_s", *state_columns}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing dataset identity columns: {sorted(missing)}")
    columns = ("trajectory_id", "event_time_s", *state_columns)
    canonical = frame.loc[:, columns].copy()
    canonical["trajectory_id"] = canonical["trajectory_id"].astype("string")
    for column in columns[1:]:
        canonical[column] = pd.to_numeric(canonical[column], errors="coerce").astype(
            "float64"
        )
    canonical = canonical.sort_values(
        ["trajectory_id", "event_time_s"], kind="stable"
    ).reset_index(drop=True)
    encoded = canonical.to_csv(
        index=False,
        header=True,
        columns=list(columns),
        float_format="%.17g",
        na_rep="NaN",
        lineterminator="\n",
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_degradation_schedule(
    frame: pd.DataFrame,
    output_directory: Path,
    *,
    config: DegradationConfig,
    input_dataset_identity: str,
    schedule_role: str,
) -> dict[str, Any]:
    """Persist one canonical schedule and write its manifest last."""
    schedule = canonicalize_degradation_schedule(frame)
    digest = degradation_schedule_sha256(schedule)
    scenario_id = degradation_scenario_id(config)
    output_directory.mkdir(parents=True, exist_ok=True)
    schedule_path = output_directory / "schedule.parquet"
    manifest_path = output_directory / "schedule-manifest.json"
    temporary_schedule = output_directory / ".schedule.parquet.tmp"
    temporary_manifest = output_directory / ".schedule-manifest.json.tmp"
    schedule.to_parquet(temporary_schedule, index=False)
    temporary_schedule.replace(schedule_path)
    manifest: dict[str, Any] = {
        "schema_version": SCHEDULE_SCHEMA_VERSION,
        "scenario_id": scenario_id,
        "schedule_role": schedule_role,
        "scenario_configuration": asdict(config),
        "input_dataset_identity": input_dataset_identity,
        "row_count": len(schedule),
        "sha256": digest,
        "schedule_file": schedule_path.name,
    }
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary_manifest.replace(manifest_path)
    return manifest


def load_degradation_schedule(
    output_directory: Path,
    *,
    expected_input_dataset_identity: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a schedule only after verifying identity, row count, and hash."""
    manifest_path = output_directory / "schedule-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing schedule manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("input_dataset_identity") != expected_input_dataset_identity:
        raise ValueError("Schedule input dataset identity does not match")
    schedule_path = output_directory / str(manifest.get("schedule_file"))
    if not schedule_path.is_file():
        raise FileNotFoundError(f"Missing schedule data: {schedule_path}")
    schedule = canonicalize_degradation_schedule(pd.read_parquet(schedule_path))
    if len(schedule) != manifest.get("row_count"):
        raise ValueError("Schedule row count does not match its manifest")
    if degradation_schedule_sha256(schedule) != manifest.get("sha256"):
        raise ValueError("Schedule SHA-256 does not match its manifest")
    return schedule, manifest


def attach_degradation_schedule(
    truth: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    scenario_id: str,
) -> pd.DataFrame:
    """Attach a verified schedule to truth using its unique observation keys."""
    keys = ["trajectory_id", "event_time_s"]
    if truth.duplicated(keys).any():
        raise ValueError("Truth keys must be unique before attaching a schedule")
    canonical = canonicalize_degradation_schedule(schedule)
    result = truth.merge(canonical, on=keys, how="left", validate="one_to_one")
    if result["simulated_delay_s"].isna().any():
        raise ValueError("Schedule does not cover every truth observation")
    if len(result) != len(truth):
        raise ValueError("Schedule attachment changed the truth row count")
    result["degradation_scenario_id"] = scenario_id
    return result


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
