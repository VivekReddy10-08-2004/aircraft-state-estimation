"""Shared GRU/LSTM models and deterministic sequence-training utilities."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from aircraft_state_estimation.data.windows import WindowDataset

ModelType = Literal["gru", "lstm"]
SHARED_TARGET_NAMES = (
    "east_m",
    "north_m",
    "up_m",
    "velocity_east_mps",
    "velocity_north_mps",
    "velocity_up_mps",
)


@dataclass(frozen=True)
class RecurrentTrainingConfig:
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 1e-3
    batch_size: int = 128
    epochs: int = 20
    random_seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_layers <= 0:
            raise ValueError("hidden_size and num_layers must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.learning_rate <= 0 or self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError(
                "learning_rate, batch_size, and epochs must be positive"
            )


@dataclass(frozen=True)
class SequenceStandardizer:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: np.ndarray
    target_scale: np.ndarray
    missing_indicator_index: int | None

    def transform_features(self, values: np.ndarray) -> np.ndarray:
        transformed = (values - self.feature_mean) / self.feature_scale
        if self.missing_indicator_index is not None:
            missing = values[..., self.missing_indicator_index] > 0.5
            transformed[missing] = 0.0
            transformed[..., self.missing_indicator_index] = values[
                ..., self.missing_indicator_index
            ]
        return transformed.astype(np.float32)

    def transform_targets(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.target_mean) / self.target_scale).astype(np.float32)

    def inverse_targets(self, values: np.ndarray) -> np.ndarray:
        return values * self.target_scale + self.target_mean


class RecurrentStateEstimator(nn.Module):
    """One recurrent architecture with GRU/LSTM selected by configuration."""

    def __init__(
        self,
        *,
        model_type: ModelType,
        input_size: int,
        output_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if model_type not in ("gru", "lstm"):
            raise ValueError("model_type must be 'gru' or 'lstm'")
        recurrent_class = nn.GRU if model_type == "gru" else nn.LSTM
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.model_type = model_type
        self.recurrent = recurrent_class(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.recurrent(features)
        return self.output(sequence[:, -1, :])


@dataclass(frozen=True)
class RecurrentTrainingResult:
    model: RecurrentStateEstimator
    standardizer: SequenceStandardizer
    history: pd.DataFrame
    model_type: ModelType


class _ArraySequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        self.features = torch.from_numpy(features.astype(np.float32, copy=False))
        self.targets = torch.from_numpy(targets.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


class _ArrayFeatureDataset(Dataset[torch.Tensor]):
    def __init__(self, features: np.ndarray) -> None:
        self.features = torch.from_numpy(features.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.features[index]


def fit_sequence_standardizer(
    dataset: WindowDataset,
    *,
    training_partition: str = "train",
) -> SequenceStandardizer:
    """Fit feature and target scaling exclusively on training windows."""
    _validate_window_dataset(dataset)
    training = dataset.metadata["partition"].eq(training_partition).to_numpy()
    if not training.any():
        raise ValueError(f"No windows found for partition {training_partition!r}")
    training_features = dataset.features[training]
    training_targets = dataset.targets[training]
    missing_index = (
        dataset.feature_names.index("missing_indicator")
        if "missing_indicator" in dataset.feature_names
        else None
    )
    if missing_index is None:
        observed_features = training_features.reshape(-1, training_features.shape[-1])
    else:
        observed = training_features[..., missing_index] <= 0.5
        observed_features = training_features[observed]
        if not len(observed_features):
            raise ValueError("Training windows contain no observed timesteps")

    feature_mean = observed_features.mean(axis=0)
    feature_scale = observed_features.std(axis=0)
    feature_scale = np.where(feature_scale < 1e-8, 1.0, feature_scale)
    if missing_index is not None:
        feature_mean[missing_index] = 0.0
        feature_scale[missing_index] = 1.0
    target_mean = training_targets.mean(axis=0)
    target_scale = training_targets.std(axis=0)
    target_scale = np.where(target_scale < 1e-8, 1.0, target_scale)
    return SequenceStandardizer(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        missing_indicator_index=missing_index,
    )


def train_recurrent_model(
    dataset: WindowDataset,
    *,
    model_type: ModelType,
    config: RecurrentTrainingConfig | None = None,
) -> RecurrentTrainingResult:
    """Train GRU or LSTM with the same data path and hyperparameter contract."""
    config = config or RecurrentTrainingConfig()
    _validate_window_dataset(dataset)
    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    device = torch.device(config.device)
    standardizer = fit_sequence_standardizer(dataset)
    training = dataset.metadata["partition"].eq("train").to_numpy()
    features = standardizer.transform_features(dataset.features[training])
    targets = standardizer.transform_targets(dataset.targets[training])
    training_data = _ArraySequenceDataset(features, targets)
    generator = torch.Generator().manual_seed(config.random_seed)
    loader = DataLoader(
        training_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    model = RecurrentStateEstimator(
        model_type=model_type,
        input_size=dataset.features.shape[-1],
        output_size=dataset.targets.shape[-1],
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()
    history: list[dict[str, float | int]] = []

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        sample_count = 0
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_features)
            loss = loss_function(predictions, batch_targets)
            loss.backward()
            optimizer.step()
            batch_size = len(batch_features)
            total_loss += float(loss.detach()) * batch_size
            sample_count += batch_size
        history.append(
            {"epoch": epoch + 1, "training_mse": total_loss / sample_count}
        )

    model.eval()
    return RecurrentTrainingResult(
        model=model,
        standardizer=standardizer,
        history=pd.DataFrame(history),
        model_type=model_type,
    )


def predict_recurrent_model(
    dataset: WindowDataset,
    training_result: RecurrentTrainingResult,
    *,
    partition: str = "test",
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Emit recurrent predictions using the shared evaluation-column contract."""
    _validate_window_dataset(dataset)
    if dataset.target_names != SHARED_TARGET_NAMES:
        raise ValueError(
            "Recurrent evaluation requires the shared six-state target ordering"
        )
    selected = dataset.metadata["partition"].eq(partition).to_numpy()
    if not selected.any():
        return pd.DataFrame()
    features = training_result.standardizer.transform_features(
        dataset.features[selected]
    )
    loader: DataLoader[torch.Tensor] = DataLoader(
        _ArrayFeatureDataset(features), batch_size=batch_size, shuffle=False
    )
    device = next(training_result.model.parameters()).device
    normalized_predictions: list[np.ndarray] = []
    training_result.model.eval()
    with torch.no_grad():
        for batch in loader:
            normalized_predictions.append(
                training_result.model(batch.to(device)).cpu().numpy()
            )
    predicted = training_result.standardizer.inverse_targets(
        np.concatenate(normalized_predictions)
    )
    truth = dataset.targets[selected]
    result = dataset.metadata.loc[selected].reset_index(drop=True).copy()
    for index, name in enumerate(SHARED_TARGET_NAMES):
        result[f"true_{name}"] = truth[:, index]
        result[f"predicted_{name}"] = predicted[:, index]
    result["model"] = training_result.model_type
    return result


def benchmark_recurrent_latency(
    dataset: WindowDataset,
    training_result: RecurrentTrainingResult,
    *,
    partition: str = "test",
    sample_size: int = 1_000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Measure single-window model inference without preprocessing time."""
    selected = np.flatnonzero(dataset.metadata["partition"].eq(partition).to_numpy())
    if not len(selected):
        return pd.DataFrame(columns=["latency_ns"])
    rng = np.random.default_rng(random_seed)
    indices = rng.choice(selected, size=min(sample_size, len(selected)), replace=False)
    features = training_result.standardizer.transform_features(dataset.features[indices])
    device = next(training_result.model.parameters()).device
    model = training_result.model
    model.eval()
    latency = np.empty(len(features), dtype=np.int64)
    with torch.no_grad():
        for index, feature in enumerate(features):
            tensor = torch.from_numpy(feature[None, ...]).to(device)
            start = perf_counter_ns()
            model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency[index] = perf_counter_ns() - start
    return pd.DataFrame({"latency_ns": latency})


def _validate_window_dataset(dataset: WindowDataset) -> None:
    if len(dataset.features) != len(dataset.targets) or len(dataset.features) != len(
        dataset.metadata
    ):
        raise ValueError("Window features, targets, and metadata must align")
    if dataset.features.ndim != 3 or dataset.targets.ndim != 2:
        raise ValueError("Expected rank-3 features and rank-2 targets")
    if dataset.features.shape[-1] != len(dataset.feature_names):
        raise ValueError("feature_names do not match the feature tensor")
    if dataset.targets.shape[-1] != len(dataset.target_names):
        raise ValueError("target_names do not match the target tensor")
    if "partition" not in dataset.metadata:
        raise ValueError("Window metadata must include partition")
