# Telemetry degradation and estimators

## Causal timing model

The degradation simulator preserves an observation's measurement time as
`event_time_s` and separately assigns `arrival_time_s`. An estimator evaluated
at time `t` may consume a retained observation only when:

```text
event_time_s <= t and arrival_time_s <= t
```

Dropped observations have no arrival time. This prevents simulated delay from
moving ground truth or leaking future telemetry into an estimator.

`DegradationConfig` supports seeded fixed and stochastic delay, independent
packet loss, burst loss, and irregular sampling. Its resolved values produce a
stable `degradation_scenario_id`, allowing every estimator to reuse the same
realization.

```python
from aircraft_state_estimation.data import (
    DegradationConfig,
    simulate_telemetry_degradation,
)

degraded = simulate_telemetry_degradation(
    trajectories,
    config=DegradationConfig(
        fixed_delay_s=10,
        packet_loss_probability=0.05,
        random_seed=42,
    ),
)
```

## Causal recurrent windows

`build_causal_sequence_windows()` constructs each sequence using only retained
observations that have arrived by its target time. Windows are left-padded and
contain explicit telemetry-age, simulated-delay, and missingness features.
Position inputs are translated so the latest accepted position is the origin;
velocity inputs stay in the trajectory-local ENU frame. The target is the
six-state correction to constant-velocity dead reckoning from that latest
observation. Prediction adds the learned correction back to the stored
dead-reckoning baseline before emitting the shared absolute-state contract.

```python
from aircraft_state_estimation.data import (
    CausalWindowConfig,
    build_causal_sequence_windows,
)

windows = build_causal_sequence_windows(
    degraded,
    config=CausalWindowConfig(history_steps=12, minimum_observations=2),
)
```

## Extended Kalman Filter

The EKF state is:

```text
[east, north, up, ground speed, heading, vertical rate]
```

Its nonlinear motion model converts speed and heading into East/North motion.
The covariance propagation uses the corresponding Jacobian, and heading
innovations are wrapped across the `-pi`/`pi` boundary. When delayed telemetry
arrives, the observed position is first propagated to its arrival time using
its reported velocity; the filter then performs the measurement update.

```python
from aircraft_state_estimation.models import predict_ekf

ekf_predictions = predict_ekf(degraded)
```

## GRU and LSTM

GRU and LSTM use the same model wrapper, dataset, training loop, scaling rules,
and prediction contract. Scaling is fit only on training windows. Padded
timesteps remain masked after scaling, and targets are transformed separately.

```python
from aircraft_state_estimation.models import (
    RecurrentTrainingConfig,
    predict_recurrent_model,
    train_recurrent_model,
)

training = train_recurrent_model(
    windows,
    model_type="gru",  # change only this value to "lstm"
    config=RecurrentTrainingConfig(epochs=20, random_seed=42),
)
predictions = predict_recurrent_model(windows, training, partition="test")
```

Both recurrent estimators and the EKF emit the shared truth and predicted state
columns consumed by `add_error_columns()` and `summarize_errors()`. Recurrent
single-window latency can be measured with `benchmark_recurrent_latency()`.

## What remains

The implementations and synthetic tests establish software behavior; they do
not establish scientific performance. Final work still requires multiple
historical dates, a frozen dataset manifest, shared seeded degradation
schedules, final training, confidence intervals, maneuver-stratified results,
and accuracy-versus-latency comparisons.
