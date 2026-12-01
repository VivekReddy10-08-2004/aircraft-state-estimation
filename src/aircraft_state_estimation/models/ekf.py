"""Delay-aware Extended Kalman Filter for aircraft state estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from aircraft_state_estimation.data.degradation import build_accepted_input_stream


@dataclass(frozen=True)
class EKFConfig:
    """Noise and initialization parameters for the kinematic EKF."""

    initial_position_variance_m2: float = 10_000.0
    initial_speed_variance_m2ps2: float = 400.0
    initial_heading_variance_rad2: float = 0.25
    initial_vertical_rate_variance_m2ps2: float = 100.0
    process_position_variance_per_s: float = 4.0
    process_speed_variance_per_s: float = 1.0
    process_heading_variance_per_s: float = 0.0025
    process_vertical_rate_variance_per_s: float = 0.25
    measurement_position_variance_m2: float = 2_500.0
    measurement_speed_variance_m2ps2: float = 25.0
    measurement_heading_variance_rad2: float = 0.01
    measurement_vertical_rate_variance_m2ps2: float = 4.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


class AircraftEKF:
    """EKF with state [east, north, up, speed, heading, vertical rate]."""

    def __init__(
        self,
        measurement: np.ndarray,
        *,
        timestamp_s: float,
        config: EKFConfig | None = None,
    ) -> None:
        self.config = config or EKFConfig()
        self.state = np.asarray(measurement, dtype=float).copy()
        if self.state.shape != (6,) or not np.isfinite(self.state).all():
            raise ValueError("measurement must contain six finite values")
        self.state[4] = _wrap_angle(self.state[4])
        self.timestamp_s = float(timestamp_s)
        self.covariance = np.diag(
            [
                self.config.initial_position_variance_m2,
                self.config.initial_position_variance_m2,
                self.config.initial_position_variance_m2,
                self.config.initial_speed_variance_m2ps2,
                self.config.initial_heading_variance_rad2,
                self.config.initial_vertical_rate_variance_m2ps2,
            ]
        )

    def predict_to(self, timestamp_s: float) -> None:
        """Propagate the state and covariance to a nondecreasing time."""
        timestamp_s = float(timestamp_s)
        dt = timestamp_s - self.timestamp_s
        if dt < 0:
            raise ValueError("EKF cannot predict backward in time")
        if dt == 0:
            return

        east, north, up, speed, heading, vertical_rate = self.state
        sin_heading = np.sin(heading)
        cos_heading = np.cos(heading)
        self.state = np.array(
            [
                east + speed * sin_heading * dt,
                north + speed * cos_heading * dt,
                up + vertical_rate * dt,
                speed,
                heading,
                vertical_rate,
            ]
        )
        jacobian = np.eye(6)
        jacobian[0, 3] = sin_heading * dt
        jacobian[0, 4] = speed * cos_heading * dt
        jacobian[1, 3] = cos_heading * dt
        jacobian[1, 4] = -speed * sin_heading * dt
        jacobian[2, 5] = dt
        process_noise = np.diag(
            [
                self.config.process_position_variance_per_s * dt,
                self.config.process_position_variance_per_s * dt,
                self.config.process_position_variance_per_s * dt,
                self.config.process_speed_variance_per_s * dt,
                self.config.process_heading_variance_per_s * dt,
                self.config.process_vertical_rate_variance_per_s * dt,
            ]
        )
        self.covariance = jacobian @ self.covariance @ jacobian.T + process_noise
        self.timestamp_s = timestamp_s

    def update(self, measurement: np.ndarray) -> None:
        """Apply a full-state nonlinear-coordinate measurement update."""
        observed = np.asarray(measurement, dtype=float)
        if observed.shape != (6,) or not np.isfinite(observed).all():
            raise ValueError("measurement must contain six finite values")
        residual = observed - self.state
        residual[4] = _wrap_angle(residual[4])
        measurement_noise = np.diag(
            [
                self.config.measurement_position_variance_m2,
                self.config.measurement_position_variance_m2,
                self.config.measurement_position_variance_m2,
                self.config.measurement_speed_variance_m2ps2,
                self.config.measurement_heading_variance_rad2,
                self.config.measurement_vertical_rate_variance_m2ps2,
            ]
        )
        innovation = self.covariance + measurement_noise
        gain = np.linalg.solve(innovation.T, self.covariance.T).T
        self.state = self.state + gain @ residual
        self.state[4] = _wrap_angle(self.state[4])
        identity = np.eye(6)
        covariance_factor = identity - gain
        self.covariance = (
            covariance_factor @ self.covariance @ covariance_factor.T
            + gain @ measurement_noise @ gain.T
        )

    def cartesian_state(self) -> np.ndarray:
        """Return the shared position and Cartesian-velocity prediction state."""
        east, north, up, speed, heading, vertical_rate = self.state
        return np.array(
            [
                east,
                north,
                up,
                speed * np.sin(heading),
                speed * np.cos(heading),
                vertical_rate,
            ]
        )


def predict_ekf(
    degraded: pd.DataFrame,
    *,
    config: EKFConfig | None = None,
) -> pd.DataFrame:
    """Evaluate the EKF causally at every ground-truth event timestamp."""
    config = config or EKFConfig()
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
        raise ValueError(f"Missing EKF columns: {sorted(missing)}")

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
    accepted_frame = build_accepted_input_stream(degraded)
    for trajectory_id, group in accepted_frame.groupby("trajectory_id", sort=False):
        truth = group.sort_values("event_time_s", kind="stable").reset_index(drop=True)
        arrivals = (
            group.loc[group["is_accepted_input"]]
            .dropna(subset=["arrival_time_s", *state_columns])
            .sort_values(["arrival_time_s", "event_time_s"], kind="stable")
            .reset_index(drop=True)
        )
        filter_: AircraftEKF | None = None
        arrival_index = 0
        latest_observation_time: float | None = None
        target_times = truth["event_time_s"].to_numpy(dtype=float)
        target_states = truth[list(state_columns)].to_numpy(dtype=float)
        arrival_times = arrivals["arrival_time_s"].to_numpy(dtype=float)
        arrival_events = arrivals["event_time_s"].to_numpy(dtype=float)
        arrival_states = arrivals[list(state_columns)].to_numpy(dtype=float)
        predicted_states = np.empty_like(target_states)
        observation_times = np.empty(len(truth), dtype=float)
        valid = np.zeros(len(truth), dtype=bool)

        for target_index, target_time in enumerate(target_times):
            while (
                arrival_index < len(arrivals)
                and arrival_times[arrival_index] <= target_time
            ):
                arrival_time = arrival_times[arrival_index]
                event_time = arrival_events[arrival_index]
                measurement = _latency_compensated_state(
                    arrival_states[arrival_index],
                    age_s=arrival_time - event_time,
                )
                if filter_ is None:
                    filter_ = AircraftEKF(
                        measurement,
                        timestamp_s=arrival_time,
                        config=config,
                    )
                else:
                    filter_.predict_to(arrival_time)
                    filter_.update(measurement)
                latest_observation_time = event_time
                arrival_index += 1

            if filter_ is None or latest_observation_time is None:
                continue
            if not np.isfinite(target_states[target_index]).all():
                continue
            filter_.predict_to(target_time)
            predicted_states[target_index] = filter_.cartesian_state()
            observation_times[target_index] = latest_observation_time
            valid[target_index] = True
        if not valid.any():
            continue
        size = int(valid.sum())
        batches["trajectory_id"].append(np.repeat(str(trajectory_id), size))
        batches["icao24"].append(truth["icao24"].to_numpy()[valid])
        batches["partition"].append(truth["partition"].to_numpy()[valid])
        batches["observation_time_s"].append(observation_times[valid])
        batches["target_time_s"].append(target_times[valid])
        batches["prediction_horizon_s"].append(
            target_times[valid] - observation_times[valid]
        )
        batches["degradation_scenario_id"].append(
            truth["degradation_scenario_id"].to_numpy()[valid]
        )
        for index, name in enumerate(state_columns):
            batches[f"true_{name}"].append(target_states[valid, index])
            batches[f"predicted_{name}"].append(predicted_states[valid, index])
    if not batches["trajectory_id"]:
        return pd.DataFrame(columns=list(batches))
    return pd.DataFrame(
        {name: np.concatenate(values) for name, values in batches.items()}
    )


def _latency_compensated_state(state: np.ndarray, *, age_s: float) -> np.ndarray:
    east, north, up, velocity_east, velocity_north, velocity_up = state
    speed = float(np.hypot(velocity_east, velocity_north))
    heading = float(np.arctan2(velocity_east, velocity_north))
    return np.array(
        [
            east + velocity_east * age_s,
            north + velocity_north * age_s,
            up + velocity_up * age_s,
            speed,
            heading,
            velocity_up,
        ]
    )


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)
