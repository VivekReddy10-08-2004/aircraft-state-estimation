"""Adapter for OpenSky public state-vector archives."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..normalize import NormalizationConfig
from ..sources import load_opensky_archive
from .base import IngestionResult

ARCHIVE_SOURCE = "opensky_public_archive"


@dataclass(frozen=True)
class OpenSkyArchiveAdapter:
    """Read an OpenSky TAR archive into the shared canonical schema."""

    archive_path: str | Path
    config: NormalizationConfig = field(default_factory=NormalizationConfig)
    read_csv_options: dict[str, Any] = field(default_factory=dict)

    def ingest(self) -> IngestionResult:
        """Normalize the archive without applying model-data cleaning rules."""
        path = Path(self.archive_path)
        if not path.exists():
            raise FileNotFoundError(f"OpenSky archive does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"OpenSky archive path is not a file: {path}")

        frame = load_opensky_archive(
            path,
            config=self.config,
            read_csv_options=self.read_csv_options,
        )
        parameters: dict[str, object] = {
            "archive_path": str(path.resolve()),
            "input_filename": path.name,
            "file_size_bytes": path.stat().st_size,
            "normalization": asdict(self.config),
            "read_csv_options": dict(self.read_csv_options),
        }
        if "nrows" in self.read_csv_options:
            parameters["development_nrows_per_member"] = self.read_csv_options[
                "nrows"
            ]

        return IngestionResult(
            frame=frame,
            source=ARCHIVE_SOURCE,
            parameters=parameters,
        )
