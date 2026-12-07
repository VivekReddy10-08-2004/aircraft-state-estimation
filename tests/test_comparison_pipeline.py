from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aircraft_state_estimation.comparison_pipeline import (
    ComparisonConfig,
    _select_training_trajectory_pool,
    load_comparison_config,
    run_comparison,
)
from aircraft_state_estimation.data import (
    CausalWindowConfig,
    SplitConfig,
    TrajectoryConfig,
)
from aircraft_state_estimation.models import RecurrentTrainingConfig

torch.set_num_threads(1)


def test_pilot_config_is_training_ready() -> None:
    config = load_comparison_config(
        Path(__file__).parents[1] / "configs/comparison-pilot2-1hz.yaml"
    )

    assert config.evaluation_partition == "reporting"
    assert config.dataset_role == "development_only"
    assert config.recurrent.batch_size == 256
    assert config.recurrent.epochs >= 20
    assert config.training_windows_per_scenario >= 50_000
    assert config.training_trajectory_fraction == 1.0
    assert config.trajectory.maximum_implied_vertical_speed_mps == 100


def write_ingestion_output(path: Path) -> None:
    rows = []
    for aircraft_index in range(6):
        icao24 = f"a{aircraft_index:05x}"
        for step in range(12):
            timestamp = float(step)
            rows.append(
                {
                    "icao24": icao24,
                    "timestamp_s": timestamp,
                    "last_position_update_s": timestamp,
                    "latitude_deg": 40.0 + aircraft_index * 0.01 + step * 0.0001,
                    "longitude_deg": -73.0,
                    "baro_altitude_m": 1000.0 + step,
                    "geo_altitude_m": 1005.0 + step,
                    "ground_speed_mps": 120.0,
                    "heading_deg": 0.0,
                    "vertical_rate_mps": 1.0,
                }
            )
    frame = pd.DataFrame(rows)
    path.mkdir()
    frame.to_parquet(path / "cleaned.parquet", index=False)
    (path / "ingestion-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "run_id": "test-ingestion",
                "source": "static_test",
                "cleaned_rows": len(frame),
            }
        )
    )


def test_comparison_runner_smoke_test(tmp_path: Path) -> None:
    ingestion = tmp_path / "ingestion"
    output = tmp_path / "comparison"
    write_ingestion_output(ingestion)
    config = ComparisonConfig(
        ingestion_output=ingestion,
        output_dir=output,
        trajectory=TrajectoryConfig(minimum_points=3),
        split=SplitConfig(
            train_fraction=0.5,
            validation_fraction=1 / 3,
            test_fraction=1 / 6,
            random_seed=3,
        ),
        windows=CausalWindowConfig(history_steps=3, minimum_observations=2),
        recurrent=RecurrentTrainingConfig(
            hidden_size=4,
            batch_size=4,
            epochs=1,
            random_seed=4,
            device="cpu",
        ),
        delays_s=(0.0,),
        loss_probabilities=(0.0,),
        training_seed_base=100,
        evaluation_seed_base=200,
        training_windows_per_scenario=2,
        validation_windows_per_scenario=1,
        evaluation_partition="reporting",
        dataset_role="development_only",
    )

    report = run_comparison(config)

    assert report["evaluation_target_count"] > 0
    assert report["evaluation_partition"] == "reporting"
    assert report["dataset_role"] == "development_only"
    assert report["peak_memory_bytes"] > 0
    assert set(report["stage_elapsed_s"]) == {
        "preparation",
        "training_mixture",
        "recurrent_training",
        "evaluation",
    }
    assert all(elapsed > 0 for elapsed in report["stage_elapsed_s"].values())
    assert sum(report["stage_elapsed_s"].values()) <= report["elapsed_s"]
    assert len(report["scenarios"]) == 1
    assert set(report["scenarios"][0]["models"]) == {
        "dead_reckoning",
        "ekf",
        "gru",
        "lstm",
    }
    manifest = pd.read_parquet(output / "prepared" / "split-manifest.parquet")
    by_partition = manifest.groupby("partition")["icao24"].agg(set)
    assert by_partition["validation"] and by_partition["reporting"]
    assert not by_partition["validation"] & by_partition["reporting"]
    assert report["split_aircraft"]["reporting"] == len(by_partition["reporting"])
    assert (output / "run-report.json").is_file()
    assert (output / "models" / "gru.pt").is_file()
    assert (output / "metrics.csv").is_file()
    schedule_manifests = list(output.glob("schedules/**/schedule-manifest.json"))
    assert len(schedule_manifests) == 2
    assert np.isfinite(report["training"]["gru"]["best_validation_mse"])
    for pool in report["training_trajectory_pool"].values():
        assert pool["trajectory_count"] == pool["available_trajectory_count"]
        assert pool["row_count"] == pool["available_row_count"]
    scenario = report["scenarios"][0]
    assert scenario["common_scoring_target_count"] > 0
    assert {
        details["scoring_target_count"] for details in scenario["models"].values()
    } == {scenario["common_scoring_target_count"]}

    for forbidden in ("test", "validation"):
        with pytest.raises(ValueError, match="evaluates only train or reporting"):
            run_comparison(
                replace(
                    config,
                    output_dir=tmp_path / f"forbidden-{forbidden}-evaluation",
                    evaluation_partition=forbidden,
                )
            )


def test_training_trajectory_fractions_are_nested_and_keep_full_validation() -> None:
    rows: list[dict[str, str]] = []
    for partition, count in (("train", 8), ("validation", 4)):
        for index in range(count):
            rows.extend(
                {
                    "trajectory_id": f"{partition}-{index}",
                    "partition": partition,
                }
                for _ in range(index + 10)
            )
    source = pd.DataFrame(rows)
    quarter, quarter_report = _select_training_trajectory_pool(
        source,
        required_windows={"train": 1, "validation": 1},
        random_seed=42,
        training_fraction=0.25,
    )
    half, half_report = _select_training_trajectory_pool(
        source,
        required_windows={"train": 1, "validation": 1},
        random_seed=42,
        training_fraction=0.5,
    )
    full, full_report = _select_training_trajectory_pool(
        source,
        required_windows={"train": 1, "validation": 1},
        random_seed=42,
        training_fraction=1.0,
    )

    quarter_train = set(quarter.loc[quarter["partition"].eq("train"), "trajectory_id"])
    half_train = set(half.loc[half["partition"].eq("train"), "trajectory_id"])
    full_train = set(full.loc[full["partition"].eq("train"), "trajectory_id"])
    assert quarter_train < half_train < full_train
    assert quarter_report["train"]["trajectory_count"] == 2
    assert half_report["train"]["trajectory_count"] == 4
    assert full_report["train"]["trajectory_count"] == 8
    assert quarter_report["validation"]["trajectory_count"] == 4
    assert half_report["validation"] == full_report["validation"]


def test_parallel_scenarios_match_serial_run(tmp_path: Path) -> None:
    ingestion = tmp_path / "ingestion"
    write_ingestion_output(ingestion)
    base = ComparisonConfig(
        ingestion_output=ingestion,
        output_dir=tmp_path / "serial",
        trajectory=TrajectoryConfig(minimum_points=3),
        split=SplitConfig(
            train_fraction=0.5,
            validation_fraction=1 / 3,
            test_fraction=1 / 6,
            random_seed=3,
        ),
        windows=CausalWindowConfig(history_steps=3, minimum_observations=2),
        recurrent=RecurrentTrainingConfig(
            hidden_size=4,
            batch_size=4,
            epochs=2,
            random_seed=4,
            device="cpu",
        ),
        delays_s=(0.0, 2.0),
        loss_probabilities=(0.0, 0.2),
        training_seed_base=100,
        evaluation_seed_base=200,
        training_windows_per_scenario=2,
        validation_windows_per_scenario=1,
        evaluation_partition="reporting",
        dataset_role="development_only",
        workers=1,
    )

    serial = run_comparison(base)
    parallel = run_comparison(
        replace(base, output_dir=tmp_path / "parallel", workers=2)
    )

    def stable(report: dict[str, object]) -> object:
        scenarios = [
            {key: value for key, value in scenario.items() if "elapsed" not in key}
            for scenario in report["scenarios"]  # type: ignore[attr-defined]
        ]
        for scenario in scenarios:
            scenario["models"] = {
                name: {
                    key: value
                    for key, value in details.items()
                    if "elapsed" not in key and "amortized" not in key
                }
                for name, details in scenario["models"].items()
            }
        return scenarios

    assert len(serial["scenarios"]) == 4
    assert stable(serial) == stable(parallel)
    assert (
        serial["training"]["gru"]["best_validation_mse"]
        == (parallel["training"]["gru"]["best_validation_mse"])
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "serial" / "metrics.csv"),
        pd.read_csv(tmp_path / "parallel" / "metrics.csv"),
    )
    assert parallel["workers"] == 2
    assert parallel["peak_worker_memory_bytes"] > 0
