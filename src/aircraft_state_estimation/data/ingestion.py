"""Configuration-driven orchestration for OpenSky source adapters."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import yaml

from .adapters import (
    GeographicBounds,
    OpenSkyArchiveAdapter,
    OpenSkyTrinoAdapter,
    StateVectorAdapter,
)
from .normalize import NormalizationConfig, clean_state_vectors, quality_report
from .schema import SCHEMA_VERSION

OUTPUT_FILENAMES = (
    "normalized.parquet",
    "cleaned.parquet",
    "quality-report.json",
    "ingestion-manifest.json",
)


@dataclass(frozen=True)
class ArchiveSourceConfig:
    path: Path
    nrows: int | None = None

    def __post_init__(self) -> None:
        if self.nrows is not None and self.nrows <= 0:
            raise ValueError("source.nrows must be positive")


@dataclass(frozen=True)
class TrinoSourceConfig:
    start_hour: int
    end_hour: int
    region: GeographicBounds | None = None
    limit_per_hour: int | None = None
    request_id: str | None = None


SourceConfig = ArchiveSourceConfig | TrinoSourceConfig


@dataclass(frozen=True)
class IngestionConfig:
    source: SourceConfig
    normalization: NormalizationConfig
    output_dir: Path


def load_ingestion_config(path: str | Path) -> IngestionConfig:
    """Parse a strict ingestion YAML configuration."""
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text())
    if not isinstance(raw, dict):
        raise TypeError("Ingestion configuration must be a YAML mapping")
    _reject_unknown_keys(raw, {"source", "normalization", "output_dir"}, "root")

    source_raw = raw.get("source")
    if not isinstance(source_raw, dict):
        raise TypeError("source must be a mapping")
    normalization_raw = raw.get("normalization", {})
    if not isinstance(normalization_raw, dict):
        raise TypeError("normalization must be a mapping")
    _reject_unknown_keys(
        normalization_raw,
        {field.name for field in fields(NormalizationConfig)},
        "normalization",
    )
    normalization = NormalizationConfig(**normalization_raw)

    output_dir_raw = raw.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw.strip():
        raise ValueError("output_dir must be a non-empty path string")

    return IngestionConfig(
        source=_parse_source_config(source_raw),
        normalization=normalization,
        output_dir=Path(output_dir_raw),
    )


def build_adapter(config: IngestionConfig) -> StateVectorAdapter:
    """Construct the configured source adapter."""
    source = config.source
    if isinstance(source, ArchiveSourceConfig):
        read_options = {"nrows": source.nrows} if source.nrows is not None else {}
        return OpenSkyArchiveAdapter(
            archive_path=source.path,
            config=config.normalization,
            read_csv_options=read_options,
        )
    return OpenSkyTrinoAdapter(
        start_hour=source.start_hour,
        end_hour=source.end_hour,
        region=source.region,
        limit_per_hour=source.limit_per_hour,
        config=config.normalization,
        request_id=source.request_id,
    )


def run_ingestion(
    config: IngestionConfig,
    *,
    adapter: StateVectorAdapter | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute normalization, cleaning, audit, and atomic artifact writes."""
    output_dir = config.output_dir
    final_paths = {name: output_dir / name for name in OUTPUT_FILENAMES}
    existing = [path for path in final_paths.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Ingestion output already exists ({names}); use --overwrite"
        )

    result = (adapter or build_adapter(config)).ingest()
    cleaned = clean_state_vectors(result.frame, config=config.normalization)
    report = quality_report(
        result.frame,
        cleaned=cleaned,
        config=config.normalization,
    )
    run_id = uuid4().hex
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": result.source,
        "source_parameters": result.parameters,
        "schema_version": SCHEMA_VERSION,
        "normalized_rows": len(result.frame),
        "cleaned_rows": len(cleaned),
        "unique_aircraft": int(result.frame["icao24"].dropna().nunique()),
        "timestamp_min_s": _optional_float(result.frame["timestamp_s"].min()),
        "timestamp_max_s": _optional_float(result.frame["timestamp_s"].max()),
        "normalization": asdict(config.normalization),
        "outputs": {name: name for name in OUTPUT_FILENAMES},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths = {
        name: output_dir / f".{name}.{run_id}.tmp" for name in OUTPUT_FILENAMES
    }
    try:
        result.frame.to_parquet(temporary_paths["normalized.parquet"], index=False)
        cleaned.to_parquet(temporary_paths["cleaned.parquet"], index=False)
        _write_json(temporary_paths["quality-report.json"], report)
        _write_json(temporary_paths["ingestion-manifest.json"], manifest)

        # The manifest is the completion marker and is therefore installed last.
        # Remove an old completion marker before replacing any artifacts so an
        # interrupted overwrite cannot look like a successfully completed run.
        if overwrite:
            final_paths["ingestion-manifest.json"].unlink(missing_ok=True)
        for name in OUTPUT_FILENAMES[:-1]:
            os.replace(temporary_paths[name], final_paths[name])
        os.replace(
            temporary_paths["ingestion-manifest.json"],
            final_paths["ingestion-manifest.json"],
        )
    finally:
        for path in temporary_paths.values():
            path.unlink(missing_ok=True)

    return manifest


def load_ingestion_output(
    output_directory: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a completed ingestion output only when its manifest is present."""
    if not output_directory.is_dir():
        raise NotADirectoryError(
            f"Ingestion output is not a directory: {output_directory}"
        )
    manifest_path = output_directory / "ingestion-manifest.json"
    cleaned_path = output_directory / "cleaned.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing ingestion manifest: {manifest_path}")
    if not cleaned_path.is_file():
        raise FileNotFoundError(f"Missing cleaned ingestion data: {cleaned_path}")
    manifest = json.loads(manifest_path.read_text())
    cleaned = pd.read_parquet(cleaned_path)
    expected_rows = manifest.get("cleaned_rows")
    if not isinstance(expected_rows, int) or expected_rows != len(cleaned):
        raise ValueError(
            "Ingestion manifest cleaned_rows does not match cleaned.parquet"
        )
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            "Ingestion manifest schema version does not match the current schema"
        )
    return cleaned, manifest


def _parse_source_config(raw: dict[str, Any]) -> SourceConfig:
    source_type = raw.get("type")
    if source_type == "opensky_archive":
        _reject_unknown_keys(raw, {"type", "path", "nrows"}, "source")
        path = raw.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("source.path must be a non-empty path string")
        nrows = raw.get("nrows")
        if nrows is not None and (
            isinstance(nrows, bool) or not isinstance(nrows, int)
        ):
            raise ValueError("source.nrows must be an integer")
        return ArchiveSourceConfig(path=Path(path), nrows=nrows)

    if source_type == "opensky_trino":
        _reject_unknown_keys(
            raw,
            {
                "type",
                "start_hour_utc",
                "end_hour_utc",
                "region",
                "limit_per_hour",
                "request_id",
            },
            "source",
        )
        region_raw = raw.get("region")
        region = None
        if region_raw is not None:
            if not isinstance(region_raw, dict):
                raise ValueError("source.region must be a mapping")
            allowed = {field.name for field in fields(GeographicBounds)}
            _reject_unknown_keys(region_raw, allowed, "source.region")
            try:
                region = GeographicBounds(**region_raw)
            except TypeError as error:
                raise ValueError(f"Invalid source.region: {error}") from error

        limit = raw.get("limit_per_hour")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int)
        ):
            raise ValueError("source.limit_per_hour must be an integer")
        request_id = raw.get("request_id")
        if request_id is not None and not isinstance(request_id, str):
            raise ValueError("source.request_id must be a string")
        return TrinoSourceConfig(
            start_hour=_parse_utc_hour(raw.get("start_hour_utc"), "start_hour_utc"),
            end_hour=_parse_utc_hour(raw.get("end_hour_utc"), "end_hour_utc"),
            region=region,
            limit_per_hour=limit,
            request_id=request_id,
        )

    raise ValueError("source.type must be 'opensky_archive' or 'opensky_trino'")


def _parse_utc_hour(value: Any, name: str) -> int:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"source.{name} is not valid ISO 8601") from error
    else:
        raise TypeError(f"source.{name} must be an ISO 8601 UTC value")
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"source.{name} must use UTC")
    if any((parsed.minute, parsed.second, parsed.microsecond)):
        raise ValueError(f"source.{name} must be aligned to a UTC hour")
    return int(parsed.timestamp())


def _reject_unknown_keys(
    values: dict[str, Any],
    allowed: set[str],
    section: str,
) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {section} keys: {sorted(unknown)}")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
