"""Source adapters for canonical aircraft state-vector ingestion."""

from .archive import ARCHIVE_SOURCE, OpenSkyArchiveAdapter
from .base import IngestionResult, StateVectorAdapter
from .trino import (
    TRINO_SOURCE,
    GeographicBounds,
    OpenSkyTrinoAdapter,
    TrinoQueryTimeoutError,
    TrinoQueryTooSlowError,
    build_state_vectors_query,
)

__all__ = [
    "ARCHIVE_SOURCE",
    "TRINO_SOURCE",
    "GeographicBounds",
    "IngestionResult",
    "OpenSkyArchiveAdapter",
    "OpenSkyTrinoAdapter",
    "StateVectorAdapter",
    "TrinoQueryTimeoutError",
    "TrinoQueryTooSlowError",
    "build_state_vectors_query",
]
