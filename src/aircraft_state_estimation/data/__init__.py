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
    attach_degradation_schedule,
    available_observations,
    build_accepted_input_stream,
    canonicalize_degradation_schedule,
    degradation_input_identity,
    degradation_scenario_id,
    degradation_schedule_sha256,
    load_degradation_schedule,
    save_degradation_schedule,
    simulate_telemetry_degradation,
)
from .ingestion import (
    ArchiveSourceConfig,
    IngestionConfig,
    TrinoSourceConfig,
    build_adapter,
    load_ingestion_config,
    load_ingestion_output,
    run_ingestion,
)
from .normalize import (
    NormalizationConfig,
    clean_state_vectors,
    normalize_state_vectors,
    quality_report,
)
from .observations import (
    ObservationConstructionReport,
    construct_position_observations,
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
    "ObservationConstructionReport",
    "OpenSkyArchiveAdapter",
    "OpenSkyTrinoAdapter",
    "SplitConfig",
    "StateVectorAdapter",
    "TrajectoryConfig",
    "TrinoSourceConfig",
    "WindowConfig",
    "add_local_enu_coordinates",
    "attach_degradation_schedule",
    "available_observations",
    "build_accepted_input_stream",
    "build_adapter",
    "build_causal_sequence_windows",
    "build_fixed_windows",
    "canonicalize_degradation_schedule",
    "clean_state_vectors",
    "construct_position_observations",
    "construct_trajectories",
    "create_split_manifest",
    "degradation_input_identity",
    "degradation_scenario_id",
    "degradation_schedule_sha256",
    "load_degradation_schedule",
    "load_ingestion_config",
    "load_ingestion_output",
    "load_opensky_archive",
    "normalize_state_vectors",
    "normalize_trino_result",
    "quality_report",
    "run_ingestion",
    "save_degradation_schedule",
    "save_window_dataset",
    "simulate_telemetry_degradation",
]
