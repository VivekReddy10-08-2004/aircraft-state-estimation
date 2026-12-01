"""Constant-velocity dead-reckoning baseline."""

from __future__ import annotations

from time import perf_counter_ns

import numpy as np
import pandas as pd

from aircraft_state_estimation.data.degradation import build_accepted_input_stream


def predict_dead_reckoning(
    frame: pd.DataFrame,
    *,
    horizons_s: tuple[int, ...] = (10, 20, 30, 60),
    interval_tolerance_s: float = 1.0,
) -> pd.DataFrame:
    """Evaluate constant-velocity propagation against future track states."""
    required = {
        "trajectory_id",
        "icao24",
        "timestamp_s",
        "partition",
        "east_m",
        "north_m",
        "up_m",
        "velocity_east_mps",
        "velocity_north_mps",
        "velocity_up_mps",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing dead-reckoning columns: {sorted(missing)}")

    base_columns = [
        "trajectory_id",
        "icao24",
        "partition",
        "timestamp_s",
        "east_m",
        "north_m",
        "up_m",
        "velocity_east_mps",
        "velocity_north_mps",
        "velocity_up_mps",
    ]
    observed = frame[base_columns].dropna().copy()
    predictions: list[pd.DataFrame] = []
    for horizon in horizons_s:
        future = observed[
            [
                "trajectory_id",
                "timestamp_s",
                "east_m",
                "north_m",
                "up_m",
                "velocity_east_mps",
                "velocity_north_mps",
                "velocity_up_mps",
            ]
        ].rename(
            columns={
                "timestamp_s": "target_time_s",
                "east_m": "true_east_m",
                "north_m": "true_north_m",
                "up_m": "true_up_m",
                "velocity_east_mps": "true_velocity_east_mps",
                "velocity_north_mps": "true_velocity_north_mps",
                "velocity_up_mps": "true_velocity_up_mps",
            }
        )
        current = observed.rename(
            columns={
                "timestamp_s": "observation_time_s",
                "east_m": "observed_east_m",
                "north_m": "observed_north_m",
                "up_m": "observed_up_m",
                "velocity_east_mps": "observed_velocity_east_mps",
                "velocity_north_mps": "observed_velocity_north_mps",
                "velocity_up_mps": "observed_velocity_up_mps",
            }
        )
        current["expected_target_time_s"] = current["observation_time_s"] + horizon
        result = current.merge(
            future,
            left_on=["trajectory_id", "expected_target_time_s"],
            right_on=["trajectory_id", "target_time_s"],
            how="inner",
            validate="many_to_one",
        )
        actual_horizon = result["target_time_s"] - result["observation_time_s"]
        result = result.loc[
            (actual_horizon - horizon).abs() <= interval_tolerance_s
        ].copy()
        result["prediction_horizon_s"] = horizon
        result["predicted_east_m"] = (
            result["observed_east_m"] + result["observed_velocity_east_mps"] * horizon
        )
        result["predicted_north_m"] = (
            result["observed_north_m"] + result["observed_velocity_north_mps"] * horizon
        )
        result["predicted_up_m"] = (
            result["observed_up_m"] + result["observed_velocity_up_mps"] * horizon
        )
        # Constant velocity predicts unchanged velocity components.
        result["predicted_velocity_east_mps"] = result["observed_velocity_east_mps"]
        result["predicted_velocity_north_mps"] = result["observed_velocity_north_mps"]
        result["predicted_velocity_up_mps"] = result["observed_velocity_up_mps"]
        predictions.append(result)

    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def predict_causal_dead_reckoning(degraded: pd.DataFrame) -> pd.DataFrame:
    """Predict each truth event from the newest causally accepted observation."""
    state_columns = (
        "east_m",
        "north_m",
        "up_m",
        "velocity_east_mps",
        "velocity_north_mps",
        "velocity_up_mps",
    )
    required = {
        "trajectory_id",
        "icao24",
        "partition",
        "event_time_s",
        "arrival_time_s",
        "is_dropped",
        "degradation_scenario_id",
        *state_columns,
    }
    missing = required - set(degraded.columns)
    if missing:
        raise ValueError(f"Missing causal dead-reckoning columns: {sorted(missing)}")

    accepted_frame = build_accepted_input_stream(degraded)
    batches: dict[str, list[np.ndarray]] = {
        "trajectory_id": [],
        "icao24": [],
        "partition": [],
        "observation_time_s": [],
        "target_time_s": [],
        "prediction_horizon_s": [],
        "degradation_scenario_id": [],
    }
    for name in state_columns:
        batches[f"true_{name}"] = []
        batches[f"predicted_{name}"] = []
    for trajectory_id, group in accepted_frame.groupby("trajectory_id", sort=False):
        truth = group.sort_values("event_time_s", kind="stable")
        arrivals = (
            group.loc[group["is_accepted_input"]]
            .dropna(subset=["arrival_time_s", *state_columns])
            .sort_values(["arrival_time_s", "event_time_s"], kind="stable")
            .reset_index(drop=True)
        )
        if arrivals.empty:
            continue
        target_times = truth["event_time_s"].to_numpy(dtype=float)
        target_states = truth[list(state_columns)].to_numpy(dtype=float)
        arrival_times = arrivals["arrival_time_s"].to_numpy(dtype=float)
        arrival_events = arrivals["event_time_s"].to_numpy(dtype=float)
        arrival_states = arrivals[list(state_columns)].to_numpy(dtype=float)
        matched = np.searchsorted(arrival_times, target_times, side="right") - 1
        valid = (matched >= 0) & np.isfinite(target_states).all(axis=1)
        if not valid.any():
            continue
        matched = matched[valid]
        selected_targets = target_states[valid]
        selected_target_times = target_times[valid]
        observation_times = arrival_events[matched]
        horizons = selected_target_times - observation_times
        if (horizons < 0).any():
            raise ValueError("Causal prediction horizon cannot be negative")
        observed = arrival_states[matched]
        predicted = observed.copy()
        predicted[:, :3] += observed[:, 3:] * horizons[:, None]
        size = int(valid.sum())
        batches["trajectory_id"].append(np.repeat(str(trajectory_id), size))
        batches["icao24"].append(truth["icao24"].to_numpy()[valid])
        batches["partition"].append(truth["partition"].to_numpy()[valid])
        batches["observation_time_s"].append(observation_times)
        batches["target_time_s"].append(selected_target_times)
        batches["prediction_horizon_s"].append(horizons)
        batches["degradation_scenario_id"].append(
            truth["degradation_scenario_id"].to_numpy()[valid]
        )
        for index, name in enumerate(state_columns):
            batches[f"true_{name}"].append(selected_targets[:, index])
            batches[f"predicted_{name}"].append(predicted[:, index])
    if not batches["trajectory_id"]:
        return pd.DataFrame(columns=list(batches))
    return pd.DataFrame(
        {name: np.concatenate(values) for name, values in batches.items()}
    )


def benchmark_latency(
    states: pd.DataFrame,
    *,
    horizon_s: float = 10.0,
    sample_size: int = 10_000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Measure scalar per-update latency separately from batch evaluation."""
    columns = [
        "east_m",
        "north_m",
        "up_m",
        "velocity_east_mps",
        "velocity_north_mps",
        "velocity_up_mps",
    ]
    values = states[columns].dropna().to_numpy(dtype=float)
    if not len(values):
        return pd.DataFrame(columns=["latency_ns"])
    rng = np.random.default_rng(random_seed)
    indices = rng.choice(len(values), size=min(sample_size, len(values)), replace=False)
    latency = np.empty(len(indices), dtype=np.int64)
    for output_index, row_index in enumerate(indices):
        state = values[row_index]
        start = perf_counter_ns()
        _predict_one(state, horizon_s)
        latency[output_index] = perf_counter_ns() - start
    return pd.DataFrame({"latency_ns": latency})


def _predict_one(state: np.ndarray, horizon_s: float) -> tuple[float, ...]:
    east, north, up, velocity_east, velocity_north, velocity_up = state
    return (
        east + velocity_east * horizon_s,
        north + velocity_north * horizon_s,
        up + velocity_up * horizon_s,
        velocity_east,
        velocity_north,
        velocity_up,
    )
