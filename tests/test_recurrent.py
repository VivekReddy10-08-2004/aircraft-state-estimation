from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from aircraft_state_estimation.data.windows import WindowDataset
from aircraft_state_estimation.models import (
    RecurrentStateEstimator,
    RecurrentTrainingConfig,
    benchmark_recurrent_latency,
    fit_sequence_standardizer,
    load_recurrent_checkpoint,
    predict_recurrent_model,
    save_recurrent_checkpoint,
    train_recurrent_model,
)

FEATURE_NAMES = (
    "east_m",
    "north_m",
    "up_m",
    "velocity_east_mps",
    "velocity_north_mps",
    "velocity_up_mps",
    "telemetry_age_s",
    "simulated_delay_s",
    "missing_indicator",
)
TARGET_NAMES = (
    "east_m",
    "north_m",
    "up_m",
    "velocity_east_mps",
    "velocity_north_mps",
    "velocity_up_mps",
)

# Tiny recurrent workloads are much faster with one BLAS thread; production
# training chooses threading outside the model API.
torch.set_num_threads(1)


def small_dataset() -> WindowDataset:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(16, 4, len(FEATURE_NAMES)))
    features[:, :, -1] = 0
    features[:, 0, :-1] = 0
    features[:, 0, -1] = 1
    targets = np.column_stack(
        [
            features[:, -1, 0] * 2,
            features[:, -1, 1] * 2,
            features[:, -1, 2] * 2,
            features[:, -1, 3],
            features[:, -1, 4],
            features[:, -1, 5],
        ]
    )
    partitions = ["train"] * 12 + ["validation"] * 2 + ["test"] * 2
    metadata = pd.DataFrame(
        {
            "trajectory_id": [f"track-{index}" for index in range(16)],
            "icao24": ["abc123"] * 16,
            "partition": partitions,
            "observation_time_s": np.arange(16, dtype=float),
            "target_time_s": np.arange(16, dtype=float) + 10,
            "prediction_horizon_s": [10.0] * 16,
            "degradation_scenario_id": ["scenario"] * 16,
        }
    )
    for name in TARGET_NAMES:
        metadata[f"baseline_{name}"] = 0.0
    return WindowDataset(
        features=features,
        targets=targets,
        metadata=metadata,
        feature_names=FEATURE_NAMES,
        target_names=TARGET_NAMES,
    )


@pytest.mark.parametrize("model_type", ["gru", "lstm"])
def test_recurrent_architectures_share_input_and_output_shapes(
    model_type: str,
) -> None:
    model = RecurrentStateEstimator(
        model_type=model_type,  # type: ignore[arg-type]
        input_size=9,
        output_size=6,
        hidden_size=8,
    )

    output = model(torch.zeros(3, 4, 9))

    assert output.shape == (3, 6)


def test_standardizer_uses_training_partition_and_preserves_padding() -> None:
    dataset = small_dataset()
    dataset.features[dataset.metadata["partition"].eq("test"), :, 0] = 10_000

    standardizer = fit_sequence_standardizer(dataset)
    transformed = standardizer.transform_features(dataset.features[:1])

    assert abs(standardizer.feature_mean[0]) < 10
    assert transformed[0, 0, -1] == 1
    assert np.allclose(transformed[0, 0, :-1], 0)


@pytest.mark.parametrize("model_type", ["gru", "lstm"])
def test_training_and_prediction_emit_shared_contract(model_type: str) -> None:
    dataset = small_dataset()
    training = train_recurrent_model(
        dataset,
        model_type=model_type,  # type: ignore[arg-type]
        config=RecurrentTrainingConfig(
            hidden_size=8,
            learning_rate=0.02,
            batch_size=12,
            epochs=5,
            random_seed=3,
        ),
    )

    predictions = predict_recurrent_model(dataset, training)
    empty_predictions = predict_recurrent_model(
        dataset, training, partition="unavailable"
    )
    latency = benchmark_recurrent_latency(dataset, training, sample_size=2)

    assert len(training.history) == 5
    assert len(predictions) == 2
    assert empty_predictions.empty
    assert {"trajectory_id", "target_time_s"} <= set(empty_predictions.columns)
    assert predictions["model"].eq(model_type).all()
    for name in TARGET_NAMES:
        assert f"true_{name}" in predictions
        assert f"predicted_{name}" in predictions
    assert len(latency) == 2
    assert latency["latency_ns"].gt(0).all()


def test_gru_can_overfit_one_small_training_batch() -> None:
    dataset = small_dataset()
    training = train_recurrent_model(
        dataset,
        model_type="gru",
        config=RecurrentTrainingConfig(
            hidden_size=16,
            learning_rate=0.03,
            batch_size=12,
            epochs=40,
            random_seed=11,
        ),
    )

    assert (
        training.history.iloc[-1]["training_mse"]
        < training.history.iloc[0]["training_mse"]
    )


def test_training_selects_validation_checkpoint_and_round_trips(tmp_path) -> None:
    dataset = small_dataset()
    training = train_recurrent_model(
        dataset,
        model_type="gru",
        config=RecurrentTrainingConfig(
            hidden_size=8,
            batch_size=12,
            epochs=4,
            random_seed=13,
        ),
    )
    path = tmp_path / "gru.pt"

    save_recurrent_checkpoint(
        training,
        path,
        feature_names=dataset.feature_names,
        target_names=dataset.target_names,
    )
    loaded, feature_names, target_names = load_recurrent_checkpoint(path)

    assert 1 <= training.best_epoch <= 4
    assert training.best_validation_mse == pytest.approx(
        training.history["validation_mse"].min()
    )
    assert loaded.best_epoch == training.best_epoch
    assert feature_names == dataset.feature_names
    assert target_names == dataset.target_names
    original = predict_recurrent_model(dataset, training)
    restored = predict_recurrent_model(dataset, loaded)
    pd.testing.assert_frame_equal(original, restored)


def test_early_stopping_ends_patience_epochs_after_best() -> None:
    patience = 2
    epochs = 40
    result = train_recurrent_model(
        small_dataset(),
        model_type="gru",
        config=RecurrentTrainingConfig(
            hidden_size=4,
            learning_rate=0.05,
            batch_size=4,
            epochs=epochs,
            early_stopping_patience=patience,
        ),
    )

    # Training stops exactly `patience` epochs after the best checkpoint,
    # unless the epoch limit comes first.
    assert len(result.history) == min(epochs, result.best_epoch + patience)
    assert result.best_validation_mse == result.history["validation_mse"].min()


def test_early_stopping_patience_must_be_positive_integer() -> None:
    for patience in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="early_stopping_patience"):
            RecurrentTrainingConfig(early_stopping_patience=patience)  # type: ignore[arg-type]


def test_zero_horizon_prediction_equals_dead_reckoning() -> None:
    dataset = small_dataset()
    dataset.metadata.loc[
        dataset.metadata["partition"].eq("validation"), ["prediction_horizon_s"]
    ] = [[0.0], [2.5]]
    dataset.metadata["baseline_east_m"] = 7.0
    training = train_recurrent_model(
        dataset,
        model_type="gru",
        config=RecurrentTrainingConfig(hidden_size=8, batch_size=12, epochs=2),
    )

    predictions = predict_recurrent_model(dataset, training, partition="validation")

    assert predictions.loc[0, "predicted_east_m"] == 7.0
    assert predictions.loc[1, "predicted_east_m"] != 7.0
