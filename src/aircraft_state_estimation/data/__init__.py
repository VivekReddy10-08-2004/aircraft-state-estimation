"""Data ingestion and normalization for aircraft state vectors."""

from .adapters import (
    GeographicBounds,
    IngestionResult,
    OpenSkyArchiveAdapter,
    OpenSkyTrinoAdapter,
    StateVectorAdapter,
)
from .coordinates import add_local_enu_coordinates
from .degradation import (
    DegradationConfig,
    available_observations,
    degradation_scenario_id,
    simulate_telemetry_degradation,
)
from .ingestion import (
    ArchiveSourceConfig,
    IngestionConfig,
    TrinoSourceConfig,
    build_adapter,
    load_ingestion_config,
    run_ingestion,
)
from .normalize import (
    NormalizationConfig,
    clean_state_vectors,
    normalize_state_vectors,
    quality_report,
)
from .sources import load_opensky_archive, normalize_trino_result
from .splits import SplitConfig, create_split_manifest
from .trajectories import TrajectoryConfig, construct_trajectories
from .windows import (
    CausalWindowConfig,
    WindowConfig,
    build_causal_sequence_windows,
    build_fixed_windows,
    save_window_dataset,
)

__all__ = [
    "ArchiveSourceConfig",
    "CausalWindowConfig",
    "DegradationConfig",
    "GeographicBounds",
    "IngestionConfig",
    "IngestionResult",
    "NormalizationConfig",
    "OpenSkyArchiveAdapter",
    "OpenSkyTrinoAdapter",
    "SplitConfig",
    "StateVectorAdapter",
    "TrajectoryConfig",
    "TrinoSourceConfig",
    "WindowConfig",
    "add_local_enu_coordinates",
    "available_observations",
    "build_adapter",
    "build_causal_sequence_windows",
    "build_fixed_windows",
    "clean_state_vectors",
    "construct_trajectories",
    "create_split_manifest",
    "degradation_scenario_id",
    "load_ingestion_config",
    "load_opensky_archive",
    "normalize_state_vectors",
    "normalize_trino_result",
    "quality_report",
    "run_ingestion",
    "save_window_dataset",
    "simulate_telemetry_degradation",
]
