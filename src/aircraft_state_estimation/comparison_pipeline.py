"""Task 7 Phase A: deterministic four-estimator comparison runner."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import resource
import shutil
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import torch
import yaml

from aircraft_state_estimation.data import (
    CausalWindowConfig,
    DegradationConfig,
    SplitConfig,
    TrajectoryConfig,
    add_local_enu_coordinates,
    attach_degradation_schedule,
    build_accepted_input_stream,
    build_causal_sequence_windows,
    construct_position_observations,
    create_split_manifest,
    degradation_input_identity,
    load_degradation_schedule,
    load_ingestion_output,
    save_degradation_schedule,
    simulate_telemetry_degradation,
)
from aircraft_state_estimation.data.windows import WindowDataset
from aircraft_state_estimation.evaluation import (
    add_error_columns,
    add_horizon_bucket,
    summarize_errors,
)
from aircraft_state_estimation.models import (
    RecurrentTrainingConfig,
    predict_causal_dead_reckoning,
    predict_ekf,
    predict_recurrent_model,
    save_recurrent_checkpoint,
    train_recurrent_model,
)

_Task = TypeVar("_Task")
_Result = TypeVar("_Result")
# Validation aircraft select checkpoints; reporting aircraft are scored.
EVALUATION_PARTITIONS = frozenset({"train", "reporting"})


@dataclass(frozen=True)
class ComparisonConfig:
    ingestion_output: Path
    output_dir: Path
    trajectory: TrajectoryConfig
    split: SplitConfig
    windows: CausalWindowConfig
    recurrent: RecurrentTrainingConfig
    delays_s: tuple[float, ...]
    loss_probabilities: tuple[float, ...]
    training_seed_base: int
    evaluation_seed_base: int
    training_windows_per_scenario: int
    validation_windows_per_scenario: int
    evaluation_partition: str
    dataset_role: str
    training_trajectory_fraction: float = 1.0
    workers: int = 1


def load_comparison_config(path: Path) -> ComparisonConfig:
    """Load the strict Phase A configuration."""
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise TypeError("Comparison configuration must be a mapping")
    allowed = {
        "ingestion_output",
        "output_dir",
        "trajectory",
        "split",
        "windows",
        "recurrent",
        "scenarios",
        "mixture",
        "evaluation",
        "parallel",
    }
    _reject_unknown(raw, allowed, "root")
    trajectory = _load_dataclass(raw, "trajectory", TrajectoryConfig)
    split = _load_dataclass(raw, "split", SplitConfig)
    split.validate()
    windows = _load_dataclass(raw, "windows", CausalWindowConfig)
    recurrent_values = _mapping(raw.get("recurrent", {}), "recurrent")
    _reject_unknown(
        recurrent_values,
        {field.name for field in fields(RecurrentTrainingConfig)},
        "recurrent",
    )
    recurrent = RecurrentTrainingConfig(**recurrent_values)
    scenarios = _mapping(raw.get("scenarios", {}), "scenarios")
    _reject_unknown(
        scenarios,
        {
            "delays_s",
            "loss_probabilities",
            "training_seed_base",
            "evaluation_seed_base",
        },
        "scenarios",
    )
    delays = _finite_nonnegative_tuple(scenarios.get("delays_s"), "delays_s")
    losses = _finite_nonnegative_tuple(
        scenarios.get("loss_probabilities"), "loss_probabilities"
    )
    if any(value > 1 for value in losses):
        raise ValueError("loss_probabilities must be at most 1")
    mixture = _mapping(raw.get("mixture", {}), "mixture")
    _reject_unknown(
        mixture,
        {
            "training_windows_per_scenario",
            "validation_windows_per_scenario",
            "training_trajectory_fraction",
        },
        "mixture",
    )
    training_count = _positive_int(
        mixture.get("training_windows_per_scenario"),
        "training_windows_per_scenario",
    )
    validation_count = _positive_int(
        mixture.get("validation_windows_per_scenario"),
        "validation_windows_per_scenario",
    )
    training_fraction = _unit_fraction(
        mixture.get("training_trajectory_fraction", 1.0),
        "training_trajectory_fraction",
    )
    evaluation = _mapping(raw.get("evaluation", {}), "evaluation")
    _reject_unknown(evaluation, {"partition", "dataset_role"}, "evaluation")
    evaluation_partition = str(evaluation.get("partition", "reporting"))
    if evaluation_partition not in EVALUATION_PARTITIONS:
        raise ValueError("Phase A evaluation partition must be train or reporting")
    dataset_role = str(evaluation.get("dataset_role", "development_only"))
    if dataset_role != "development_only":
        raise ValueError("Phase A input must be declared development_only")
    parallel = _mapping(raw.get("parallel", {}), "parallel")
    _reject_unknown(parallel, {"workers"}, "parallel")
    workers = _positive_int(parallel.get("workers", 1), "workers")
    return ComparisonConfig(
        ingestion_output=Path(raw["ingestion_output"]),
        output_dir=Path(raw["output_dir"]),
        trajectory=trajectory,
        split=split,
        windows=windows,
        recurrent=recurrent,
        delays_s=delays,
        loss_probabilities=losses,
        training_seed_base=int(scenarios.get("training_seed_base", 10_000)),
        evaluation_seed_base=int(scenarios.get("evaluation_seed_base", 20_000)),
        training_windows_per_scenario=training_count,
        validation_windows_per_scenario=validation_count,
        evaluation_partition=evaluation_partition,
        dataset_role=dataset_role,
        training_trajectory_fraction=training_fraction,
        workers=workers,
    )


def run_comparison(
    config: ComparisonConfig, *, overwrite: bool = False
) -> dict[str, Any]:
    """Run the Phase A comparison and return its auditable report."""
    if config.evaluation_partition not in EVALUATION_PARTITIONS:
        raise ValueError(
            "Phase A evaluates only train or reporting; validation selects "
            "checkpoints and test is held out"
        )
    if config.dataset_role != "development_only":
        raise ValueError("Phase A input must be declared development_only")
    _unit_fraction(
        config.training_trajectory_fraction,
        "training_trajectory_fraction",
    )
    if config.output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {config.output_dir}; pass --overwrite"
            )
        shutil.rmtree(config.output_dir)
    config.output_dir.mkdir(parents=True)
    started = perf_counter()
    stage_started = started
    _WORKER_PEAK_RSS_BYTES[0] = 0

    cleaned, ingestion_manifest = load_ingestion_output(config.ingestion_output)
    observations, trajectory_summary, observation_report = (
        construct_position_observations(cleaned, config=config.trajectory)
    )
    observations["model_altitude_m"] = observations["baro_altitude_m"].combine_first(
        observations["geo_altitude_m"]
    )
    projected = add_local_enu_coordinates(
        observations, altitude_column="model_altitude_m"
    )
    split_manifest = _split_validation_aircraft(
        create_split_manifest(trajectory_summary, config=config.split),
        random_seed=config.split.random_seed,
    )
    projected = projected.merge(
        split_manifest[["trajectory_id", "partition"]],
        on="trajectory_id",
        how="left",
        validate="many_to_one",
    )
    _assert_aircraft_split(projected)
    projected = projected.loc[~projected["is_short"]].copy()
    _write_prepared_data(
        config.output_dir,
        projected,
        trajectory_summary,
        split_manifest,
    )
    preparation_elapsed = perf_counter() - stage_started
    stage_started = perf_counter()

    training_scenarios = _scenario_grid(config, seed_base=config.training_seed_base)
    evaluation_scenarios = _scenario_grid(config, seed_base=config.evaluation_seed_base)
    if {scenario.random_seed for scenario in training_scenarios} & {
        scenario.random_seed for scenario in evaluation_scenarios
    }:
        raise ValueError("Training and evaluation schedule seeds must be disjoint")

    mixture, training_pool_report = _build_training_mixture(
        projected,
        scenarios=training_scenarios,
        config=config,
    )
    if mixture.metadata["partition"].isin(["test", "reporting"]).any():
        raise AssertionError("Recurrent mixture contains test or reporting windows")
    training_mixture_elapsed = perf_counter() - stage_started
    stage_started = perf_counter()

    model_results = {}
    training_report: dict[str, Any] = {}
    for model_type in ("gru", "lstm"):
        train_started = perf_counter()
        result = train_recurrent_model(
            mixture,
            model_type=model_type,
            config=_resolved_recurrent_config(config.recurrent),
        )
        checkpoint = config.output_dir / "models" / f"{model_type}.pt"
        save_recurrent_checkpoint(
            result,
            checkpoint,
            feature_names=mixture.feature_names,
            target_names=mixture.target_names,
        )
        model_results[model_type] = result
        training_report[model_type] = {
            "best_epoch": result.best_epoch,
            "best_validation_mse": result.best_validation_mse,
            "epochs_run": len(result.history),
            "elapsed_s": perf_counter() - train_started,
            "checkpoint": str(checkpoint.relative_to(config.output_dir)),
        }
    recurrent_training_elapsed = perf_counter() - stage_started
    stage_started = perf_counter()

    evaluation = projected.loc[
        projected["partition"].eq(config.evaluation_partition)
    ].copy()
    if evaluation.empty:
        raise ValueError(
            f"Evaluation partition {config.evaluation_partition!r} contains no rows"
        )
    input_identity = degradation_input_identity(evaluation)
    target_columns = [
        "east_m",
        "north_m",
        "up_m",
        "velocity_east_mps",
        "velocity_north_mps",
        "velocity_up_mps",
    ]
    evaluation_target_count = len(evaluation)
    complete_evaluation_target_count = int(
        evaluation[target_columns].notna().all(axis=1).sum()
    )
    target_key_digest = _target_key_digest(evaluation)

    metric_frames: list[pd.DataFrame] = []
    scenario_reports: list[dict[str, Any]] = []
    prepared_scenarios = _ordered_parallel_map(
        _prepare_evaluation_scenario,
        evaluation_scenarios,
        workers=config.workers,
        shared={
            "evaluation": evaluation,
            "input_identity": input_identity,
            "target_key_digest": target_key_digest,
            "config": config,
        },
    )
    for prepared in prepared_scenarios:
        scenario_report, scenario_metrics = _score_evaluation_scenario(
            prepared,
            evaluation_target_count=evaluation_target_count,
            models=model_results,
            config=config,
        )
        scenario_reports.append(scenario_report)
        metric_frames.extend(scenario_metrics)

    metrics = (
        pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    )
    metrics.to_csv(config.output_dir / "metrics.csv", index=False)
    evaluation_elapsed = perf_counter() - stage_started
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "ingestion_run_id": ingestion_manifest.get("run_id"),
        "ingestion_source": ingestion_manifest.get("source"),
        "observation_construction": observation_report.to_dict(),
        "eligible_rows": len(projected),
        "eligible_trajectories": int(projected["trajectory_id"].nunique()),
        "split_aircraft": projected.groupby("partition")["icao24"].nunique().to_dict(),
        "training_mixture_windows": [
            {
                "partition": partition,
                "degradation_scenario_id": scenario_id,
                "window_count": int(count),
            }
            for (partition, scenario_id), count in mixture.metadata.groupby(
                ["partition", "degradation_scenario_id"]
            )
            .size()
            .items()
        ],
        "training_trajectory_pool": training_pool_report,
        "training": training_report,
        "evaluation_target_count": evaluation_target_count,
        "evaluation_partition": config.evaluation_partition,
        "dataset_role": config.dataset_role,
        "complete_evaluation_target_count": complete_evaluation_target_count,
        "evaluation_target_key_sha256": target_key_digest,
        "scenarios": scenario_reports,
        "configuration": _config_to_dict(config),
        "stage_elapsed_s": {
            "preparation": preparation_elapsed,
            "training_mixture": training_mixture_elapsed,
            "recurrent_training": recurrent_training_elapsed,
            "evaluation": evaluation_elapsed,
        },
        "elapsed_s": perf_counter() - started,
        "peak_memory_bytes": _peak_memory_bytes(),
        "peak_worker_memory_bytes": _WORKER_PEAK_RSS_BYTES[0],
        "workers": config.workers,
    }
    (config.output_dir / "run-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=_json_default) + "\n"
    )
    return report


def _split_validation_aircraft(
    manifest: pd.DataFrame, *, random_seed: int
) -> pd.DataFrame:
    """Move half the validation aircraft to a reporting partition.

    Checkpoint selection uses the remaining validation aircraft, so reported
    metrics never come from the data that chose the checkpoint.
    """
    validation = manifest["partition"].eq("validation")
    aircraft = np.array(sorted(manifest.loc[validation, "icao24"].unique()))
    if len(aircraft) < 2:
        raise ValueError("Validation needs at least two aircraft to split")
    np.random.default_rng(random_seed).shuffle(aircraft)
    reporting = manifest["icao24"].isin(aircraft[len(aircraft) // 2 :])
    manifest = manifest.copy()
    manifest.loc[validation & reporting, "partition"] = "reporting"
    return manifest


def _build_training_mixture(
    projected: pd.DataFrame,
    *,
    scenarios: list[DegradationConfig],
    config: ComparisonConfig,
) -> tuple[WindowDataset, dict[str, Any]]:
    source = projected.loc[projected["partition"].isin(["train", "validation"])].copy()
    source, pool_report = _select_training_trajectory_pool(
        source,
        required_windows={
            "train": config.training_windows_per_scenario,
            "validation": config.validation_windows_per_scenario,
        },
        random_seed=config.training_seed_base,
        training_fraction=config.training_trajectory_fraction,
    )
    shared = {
        "source": source,
        "input_identity": degradation_input_identity(source),
        "config": config,
    }
    sampled = list(
        _ordered_parallel_map(
            _training_scenario_windows,
            list(enumerate(scenarios)),
            workers=config.workers,
            shared=shared,
        )
    )
    return _concatenate_window_datasets(sampled), pool_report


def _training_scenario_windows(task: tuple[int, DegradationConfig]) -> WindowDataset:
    """Build one scenario's sampled training windows from worker-shared data."""
    index, scenario = task
    source: pd.DataFrame = _WORKER_SHARED["source"]
    input_identity: str = _WORKER_SHARED["input_identity"]
    config: ComparisonConfig = _WORKER_SHARED["config"]
    degraded = simulate_telemetry_degradation(source, config=scenario)
    schedule_dir = (
        config.output_dir
        / "schedules"
        / "training"
        / degraded["degradation_scenario_id"].iloc[0]
    )
    manifest = save_degradation_schedule(
        degraded,
        schedule_dir,
        config=scenario,
        input_dataset_identity=input_identity,
        schedule_role="training",
    )
    schedule, loaded_manifest = load_degradation_schedule(
        schedule_dir,
        expected_input_dataset_identity=input_identity,
    )
    if manifest["sha256"] != loaded_manifest["sha256"]:
        raise AssertionError("Persisted training schedule hash changed")
    scheduled = attach_degradation_schedule(
        source,
        schedule,
        scenario_id=str(manifest["scenario_id"]),
    )
    windows = build_causal_sequence_windows(
        scheduled,
        config=config.windows,
        maximum_windows_per_partition={
            "train": config.training_windows_per_scenario,
            "validation": config.validation_windows_per_scenario,
        },
        random_seed=config.training_seed_base + index,
    )
    counts = windows.metadata["partition"].value_counts()
    expected = {
        "train": config.training_windows_per_scenario,
        "validation": config.validation_windows_per_scenario,
    }
    for partition, required in expected.items():
        actual = int(counts.get(partition, 0))
        if actual != required:
            raise ValueError(
                f"Scenario {manifest['scenario_id']} produced {actual} "
                f"{partition} windows; {required} required"
            )
    return windows


# Data shared by every scenario task. Worker processes receive it once through
# the pool initializer; the serial path sets it in-process. Tasks then carry
# only their scenario, so both paths run identical code on identical inputs.
_WORKER_SHARED: dict[str, Any] = {}


def _initialize_worker(shared: dict[str, Any]) -> None:
    torch.set_num_threads(1)
    _WORKER_SHARED.clear()
    _WORKER_SHARED.update(shared)


def _ordered_parallel_map(
    function: Callable[[_Task], _Result],
    tasks: list[_Task],
    *,
    workers: int,
    shared: dict[str, Any],
) -> Iterator[_Result]:
    """Yield ``function(task)`` in task order, with at most ``workers`` in flight.

    Workers are spawned rather than forked so they never inherit the parent's
    CUDA context. Capping in-flight tasks also caps how many finished results
    wait in parent memory.
    """
    if workers <= 1:
        _initialize_worker(shared)
        try:
            for task in tasks:
                yield function(task)
        finally:
            _WORKER_SHARED.clear()
        return

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(shared,),
    ) as executor:
        remaining = iter(tasks)
        pending: deque[Future[tuple[_Result, int]]] = deque(
            executor.submit(_call_and_measure, function, task)
            for task in islice(remaining, workers)
        )
        while pending:
            result, worker_peak = pending.popleft().result()
            _WORKER_PEAK_RSS_BYTES[0] = max(_WORKER_PEAK_RSS_BYTES[0], worker_peak)
            for task in islice(remaining, 1):
                pending.append(executor.submit(_call_and_measure, function, task))
            yield result


# Largest peak resident memory reported by any worker in the current run.
_WORKER_PEAK_RSS_BYTES = [0]


def _call_and_measure(
    function: Callable[[_Task], _Result], task: _Task
) -> tuple[_Result, int]:
    """Run one task in a worker and return the worker's peak memory with it."""
    result = function(task)
    return result, _process_peak_rss_bytes()


def _select_training_trajectory_pool(
    source: pd.DataFrame,
    *,
    required_windows: dict[str, int],
    random_seed: int,
    training_fraction: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select nested trajectory subsets; validation always uses its full pool."""
    rng = np.random.default_rng(random_seed)
    selected_trajectories: list[str] = []
    report: dict[str, Any] = {}
    for partition, required in required_windows.items():
        partition_rows = source.loc[source["partition"].eq(partition)]
        counts = partition_rows.groupby("trajectory_id", sort=False).size()
        trajectory_ids = counts.index.to_numpy(dtype=str)
        available_trajectory_count = len(trajectory_ids)
        available_row_count = int(counts.sum())
        fraction = training_fraction if partition == "train" else 1.0
        if fraction < 1.0:
            rng.shuffle(trajectory_ids)
            selected_count = max(1, int(np.ceil(available_trajectory_count * fraction)))
            trajectory_ids = trajectory_ids[:selected_count]
        selected = trajectory_ids.tolist()
        selected_rows = int(counts.loc[selected].sum()) if selected else 0
        if selected_rows < required:
            raise ValueError(
                f"Training pool has only {selected_rows} {partition} rows; "
                f"{required} windows requested"
            )
        selected_trajectories.extend(selected)
        report[partition] = {
            "trajectory_count": len(selected),
            "row_count": selected_rows,
            "available_trajectory_count": available_trajectory_count,
            "available_row_count": available_row_count,
            "trajectory_fraction": fraction,
            "requested_windows_per_scenario": required,
        }
    pool = source.loc[source["trajectory_id"].isin(selected_trajectories)].copy()
    return pool, report


@dataclass
class _PreparedScenario:
    """CPU-side results for one evaluation scenario, ready for GPU scoring."""

    scenario: DegradationConfig
    scenario_id: str
    schedule_sha256: str
    schedule_row_count: int
    skipped_late_observations: int
    windows: WindowDataset
    windows_elapsed_s: float
    accepted_lookup: pd.DataFrame
    cpu_predictions: dict[str, tuple[pd.DataFrame, float]]


def _prepare_evaluation_scenario(scenario: DegradationConfig) -> _PreparedScenario:
    """Persist the schedule, build windows, and run the CPU estimators."""
    evaluation: pd.DataFrame = _WORKER_SHARED["evaluation"]
    input_identity: str = _WORKER_SHARED["input_identity"]
    target_key_digest: str = _WORKER_SHARED["target_key_digest"]
    config: ComparisonConfig = _WORKER_SHARED["config"]
    degraded_generated = simulate_telemetry_degradation(evaluation, config=scenario)
    scenario_id = str(degraded_generated["degradation_scenario_id"].iloc[0])
    schedule_dir = config.output_dir / "schedules" / "evaluation" / scenario_id
    manifest = save_degradation_schedule(
        degraded_generated,
        schedule_dir,
        config=scenario,
        input_dataset_identity=input_identity,
        schedule_role="evaluation",
    )
    schedule, loaded_manifest = load_degradation_schedule(
        schedule_dir,
        expected_input_dataset_identity=input_identity,
    )
    if manifest["sha256"] != loaded_manifest["sha256"]:
        raise AssertionError("Persisted evaluation schedule hash changed")
    degraded = attach_degradation_schedule(
        evaluation,
        schedule,
        scenario_id=scenario_id,
    )
    if _target_key_digest(degraded) != target_key_digest:
        raise AssertionError("Evaluation target set changed across scenarios")
    accepted = build_accepted_input_stream(degraded)
    _assert_accepted_stream(accepted)
    skipped_late = int(accepted["flag_skipped_late_observation"].sum())

    windows_started = perf_counter()
    windows = build_causal_sequence_windows(accepted, config=config.windows)
    windows_elapsed = perf_counter() - windows_started
    accepted_lookup = accepted.loc[
        accepted["is_accepted_input"],
        ["trajectory_id", "event_time_s", "arrival_time_s", "is_accepted_input"],
    ].reset_index(drop=True)
    producers: dict[str, Callable[[], pd.DataFrame]] = {
        "dead_reckoning": lambda: predict_causal_dead_reckoning(accepted),
        "ekf": lambda: predict_ekf(accepted),
    }
    cpu_predictions = {
        model_name: _run_estimator(
            model_name,
            producer,
            accepted_lookup=accepted_lookup,
            scenario_id=scenario_id,
            config=config,
        )
        for model_name, producer in producers.items()
    }
    return _PreparedScenario(
        scenario=scenario,
        scenario_id=scenario_id,
        schedule_sha256=str(manifest["sha256"]),
        schedule_row_count=int(manifest["row_count"]),
        skipped_late_observations=skipped_late,
        windows=windows,
        windows_elapsed_s=windows_elapsed,
        accepted_lookup=accepted_lookup,
        cpu_predictions=cpu_predictions,
    )


def _run_estimator(
    model_name: str,
    producer: Callable[[], pd.DataFrame],
    *,
    accepted_lookup: pd.DataFrame,
    scenario_id: str,
    config: ComparisonConfig,
) -> tuple[pd.DataFrame, float]:
    """Time one estimator, check causality, and persist its predictions."""
    started = perf_counter()
    predictions = producer()
    elapsed = perf_counter() - started
    if not predictions.empty:
        _assert_prediction_causality(predictions, accepted_lookup)
        predictions["model"] = model_name
        predictions = add_horizon_bucket(add_error_columns(predictions))
    output = config.output_dir / "evaluation" / scenario_id / model_name
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    return predictions, elapsed


def _score_evaluation_scenario(
    prepared: _PreparedScenario,
    *,
    evaluation_target_count: int,
    models: dict[str, Any],
    config: ComparisonConfig,
) -> tuple[dict[str, Any], list[pd.DataFrame]]:
    """Run the recurrent models in this process and score all four estimators."""
    scenario_id = prepared.scenario_id
    windows = prepared.windows
    prediction_results = dict(prepared.cpu_predictions)
    for model_name in ("gru", "lstm"):
        prediction_results[model_name] = _run_estimator(
            model_name,
            partial(
                predict_recurrent_model,
                windows,
                models[model_name],
                partition=config.evaluation_partition,
            ),
            accepted_lookup=prepared.accepted_lookup,
            scenario_id=scenario_id,
            config=config,
        )

    common_keys = _common_prediction_keys(
        [predictions for predictions, _ in prediction_results.values()]
    )
    common_target_count = len(common_keys)
    model_reports: dict[str, Any] = {}
    metrics: list[pd.DataFrame] = []
    for model_name, (predictions, elapsed) in prediction_results.items():
        coverage = (
            len(predictions) / evaluation_target_count
            if evaluation_target_count
            else 0.0
        )
        scored = predictions.merge(
            common_keys,
            on=["trajectory_id", "target_time_s"],
            how="inner",
            validate="one_to_one",
        )
        if scored.empty:
            model_metrics = pd.DataFrame(
                [
                    {
                        "model": model_name,
                        "degradation_scenario_id": scenario_id,
                        "coverage": coverage,
                        "prediction_count": len(predictions),
                        "scoring_target_count": 0,
                    }
                ]
            )
        else:
            model_metrics = summarize_errors(
                scored,
                group_columns=(
                    "model",
                    "degradation_scenario_id",
                    "horizon_bucket",
                ),
            )
            model_metrics["coverage"] = coverage
            model_metrics["prediction_count"] = len(predictions)
            model_metrics["scoring_target_count"] = common_target_count
        output = config.output_dir / "evaluation" / scenario_id / model_name
        model_metrics.to_csv(output / "metrics.csv", index=False)
        metrics.append(model_metrics)
        model_reports[model_name] = {
            "prediction_count": len(predictions),
            "coverage": coverage,
            "scoring_target_count": common_target_count,
            "elapsed_s": elapsed,
            "latency_scope": "end_to_end_batch_prediction",
            "amortized_execution_us_per_prediction": (
                elapsed * 1_000_000 / len(predictions) if len(predictions) else None
            ),
        }
    return (
        {
            "scenario_id": scenario_id,
            "configuration": asdict(prepared.scenario),
            "schedule_sha256": prepared.schedule_sha256,
            "schedule_row_count": prepared.schedule_row_count,
            "skipped_late_observations": prepared.skipped_late_observations,
            "window_count": len(windows.metadata),
            "window_build_elapsed_s": prepared.windows_elapsed_s,
            "common_scoring_target_count": common_target_count,
            "models": model_reports,
        },
        metrics,
    )


def _common_prediction_keys(predictions: list[pd.DataFrame]) -> pd.DataFrame:
    key_columns = ["trajectory_id", "target_time_s"]
    common: pd.DataFrame | None = None
    for frame in predictions:
        if frame.empty:
            return pd.DataFrame(columns=key_columns)
        keys = frame[key_columns]
        if keys.duplicated().any():
            raise ValueError("Estimator emitted duplicate evaluation targets")
        common = (
            keys.copy()
            if common is None
            else common.merge(keys, on=key_columns, how="inner", validate="one_to_one")
        )
    return common if common is not None else pd.DataFrame(columns=key_columns)


def _concatenate_window_datasets(datasets: list[WindowDataset]) -> WindowDataset:
    if not datasets:
        raise ValueError("At least one scenario window dataset is required")
    first = datasets[0]
    if any(
        dataset.feature_names != first.feature_names
        or dataset.target_names != first.target_names
        for dataset in datasets[1:]
    ):
        raise ValueError("Scenario window schemas do not match")
    return WindowDataset(
        features=np.concatenate([dataset.features for dataset in datasets]),
        targets=np.concatenate([dataset.targets for dataset in datasets]),
        metadata=pd.concat(
            [dataset.metadata for dataset in datasets], ignore_index=True
        ),
        feature_names=first.feature_names,
        target_names=first.target_names,
    )


def _assert_aircraft_split(frame: pd.DataFrame) -> None:
    counts = frame.groupby("icao24")["partition"].nunique()
    if counts.gt(1).any():
        raise AssertionError("An aircraft appears in more than one partition")


def _assert_accepted_stream(frame: pd.DataFrame) -> None:
    accepted = frame.loc[frame["is_accepted_input"]]
    if accepted["is_dropped"].any():
        raise AssertionError("A dropped observation entered the accepted stream")
    ordered = accepted.sort_values(
        ["trajectory_id", "arrival_time_s", "event_time_s"], kind="stable"
    )
    event_delta = ordered.groupby("trajectory_id")["event_time_s"].diff()
    if event_delta.dropna().le(0).any():
        raise AssertionError("Accepted event times are not strictly increasing")


def _assert_prediction_causality(
    predictions: pd.DataFrame,
    accepted: pd.DataFrame,
) -> None:
    arrival_lookup = accepted.loc[
        accepted["is_accepted_input"],
        ["trajectory_id", "event_time_s", "arrival_time_s"],
    ].rename(columns={"event_time_s": "observation_time_s"})
    checked = predictions.merge(
        arrival_lookup,
        on=["trajectory_id", "observation_time_s"],
        how="left",
        validate="many_to_one",
    )
    if checked["arrival_time_s"].isna().any():
        raise AssertionError("Prediction references a non-accepted observation")
    if checked["arrival_time_s"].gt(checked["target_time_s"]).any():
        raise AssertionError("Prediction uses an observation that had not arrived")


def _target_key_digest(frame: pd.DataFrame) -> str:
    import hashlib

    keys = frame[["trajectory_id", "event_time_s"]].sort_values(
        ["trajectory_id", "event_time_s"], kind="stable"
    )
    encoded = keys.to_csv(
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_prepared_data(
    output_dir: Path,
    projected: pd.DataFrame,
    summary: pd.DataFrame,
    split_manifest: pd.DataFrame,
) -> None:
    prepared = output_dir / "prepared"
    prepared.mkdir()
    projected.to_parquet(prepared / "observations.parquet", index=False)
    summary.to_parquet(prepared / "trajectory-summary.parquet", index=False)
    split_manifest.to_parquet(prepared / "split-manifest.parquet", index=False)


def _scenario_grid(
    config: ComparisonConfig,
    *,
    seed_base: int,
) -> list[DegradationConfig]:
    scenarios = []
    index = 0
    for delay in config.delays_s:
        for loss in config.loss_probabilities:
            scenarios.append(
                DegradationConfig(
                    fixed_delay_s=delay,
                    packet_loss_probability=loss,
                    random_seed=seed_base + index,
                )
            )
            index += 1
    return scenarios


def _resolved_recurrent_config(
    config: RecurrentTrainingConfig,
) -> RecurrentTrainingConfig:
    values = asdict(config)
    if values["device"] == "auto":
        values["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if values["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return RecurrentTrainingConfig(**values)


def _config_to_dict(config: ComparisonConfig) -> dict[str, Any]:
    return {
        "ingestion_output": str(config.ingestion_output),
        "output_dir": str(config.output_dir),
        "trajectory": asdict(config.trajectory),
        "split": asdict(config.split),
        "windows": asdict(config.windows),
        "recurrent": asdict(config.recurrent),
        "delays_s": config.delays_s,
        "loss_probabilities": config.loss_probabilities,
        "training_seed_base": config.training_seed_base,
        "evaluation_seed_base": config.evaluation_seed_base,
        "training_windows_per_scenario": config.training_windows_per_scenario,
        "validation_windows_per_scenario": config.validation_windows_per_scenario,
        "evaluation_partition": config.evaluation_partition,
        "dataset_role": config.dataset_role,
        "workers": config.workers,
    }


def _peak_memory_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _process_peak_rss_bytes() -> int:
    """Peak resident memory of this process alone.

    ``ru_maxrss`` survives fork and exec, so a spawned worker would report the
    parent's peak at launch time. Linux ``VmHWM`` resets on exec.
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return _peak_memory_bytes()


def _load_dataclass(raw: dict[str, Any], key: str, cls: type[Any]) -> Any:
    values = _mapping(raw.get(key, {}), key)
    _reject_unknown(values, {field.name for field in fields(cls)}, key)
    return cls(**values)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return value


def _reject_unknown(values: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}")


def _finite_nonnegative_tuple(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise TypeError(f"{name} must be a non-empty list")
    result = tuple(float(item) for item in value)
    if any(not np.isfinite(item) or item < 0 for item in result):
        raise ValueError(f"{name} values must be finite and nonnegative")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} values must be unique")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _unit_fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result) or not 0 < result <= 1:
        raise ValueError(f"{name} must be greater than 0 and at most 1")
    return result


def _json_default(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Task 7 four-estimator comparison"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--training-trajectory-fraction", type=float)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_comparison_config(args.config)
    if args.output_dir is not None:
        config = replace(config, output_dir=args.output_dir)
    if args.training_trajectory_fraction is not None:
        config = replace(
            config,
            training_trajectory_fraction=args.training_trajectory_fraction,
        )
    report = run_comparison(config, overwrite=args.overwrite)
    print(f"Eligible rows: {report['eligible_rows']:,}")
    print(f"Evaluation targets: {report['evaluation_target_count']:,}")
    print(f"Scenarios: {len(report['scenarios'])}")


if __name__ == "__main__":
    main()
