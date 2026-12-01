from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from aircraft_state_estimation.data import (
    ArchiveSourceConfig,
    IngestionConfig,
    IngestionResult,
    NormalizationConfig,
    OpenSkyArchiveAdapter,
    OpenSkyTrinoAdapter,
    build_adapter,
    load_ingestion_config,
    load_ingestion_output,
    normalize_state_vectors,
    run_ingestion,
)


class StaticAdapter:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def ingest(self) -> IngestionResult:
        return IngestionResult(
            frame=self.frame,
            source="static_test",
            parameters={"fixture": "one-row"},
        )


def normalized_frame() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "time": [100.0],
            "icao24": ["abc123"],
            "lat": [44.0],
            "lon": [-68.0],
            "velocity": [200.0],
            "heading": [90.0],
            "vertrate": [1.0],
            "onground": [False],
            "lastposupdate": [99.0],
            "lastcontact": [99.0],
        }
    )
    return normalize_state_vectors(raw, source="static_test")


def write_yaml(path: Path, content: str) -> None:
    path.write_text(content)


def test_load_archive_configuration_and_build_adapter(tmp_path: Path) -> None:
    config_path = tmp_path / "archive.yaml"
    write_yaml(
        config_path,
        """
source:
  type: opensky_archive
  path: data/raw/sample.tar
  nrows: 100
normalization:
  maximum_contact_age_s: 20
output_dir: artifacts/ingestion/archive
""",
    )

    config = load_ingestion_config(config_path)
    adapter = build_adapter(config)

    assert isinstance(config.source, ArchiveSourceConfig)
    assert config.source.nrows == 100
    assert config.normalization.maximum_contact_age_s == 20
    assert isinstance(adapter, OpenSkyArchiveAdapter)
    assert adapter.read_csv_options == {"nrows": 100}


def test_load_trino_configuration_and_build_adapter(tmp_path: Path) -> None:
    config_path = tmp_path / "trino.yaml"
    write_yaml(
        config_path,
        """
source:
  type: opensky_trino
  start_hour_utc: 2022-01-17T07:00:00Z
  end_hour_utc: 2022-01-17T08:00:00Z
  limit_per_hour: 1000
  region:
    min_latitude_deg: 39.0
    max_latitude_deg: 45.5
    min_longitude_deg: -76.0
    max_longitude_deg: -66.0
output_dir: artifacts/ingestion/trino
""",
    )

    config = load_ingestion_config(config_path)
    adapter = build_adapter(config)

    assert isinstance(adapter, OpenSkyTrinoAdapter)
    assert adapter.end_hour - adapter.start_hour == 3600
    assert adapter.limit_per_hour == 1000
    assert adapter.region is not None


@pytest.mark.parametrize(
    "yaml_content",
    [
        "source: {type: unknown}\noutput_dir: artifacts/test\n",
        (
            "source: {type: opensky_archive, path: x, surprise: true}\n"
            "output_dir: artifacts/test\n"
        ),
        (
            "source: {type: opensky_archive, path: x}\n"
            "normalization: {mystery: 1}\noutput_dir: artifacts/test\n"
        ),
        (
            "source: {type: opensky_trino, "
            "start_hour_utc: '2022-01-17T07:30:00Z', "
            "end_hour_utc: '2022-01-17T08:00:00Z'}\n"
            "output_dir: artifacts/test\n"
        ),
    ],
)
def test_configuration_rejects_invalid_or_unknown_values(
    tmp_path: Path,
    yaml_content: str,
) -> None:
    config_path = tmp_path / "invalid.yaml"
    write_yaml(config_path, yaml_content)

    with pytest.raises(ValueError):
        load_ingestion_config(config_path)


def test_run_ingestion_writes_auditable_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    config = IngestionConfig(
        source=ArchiveSourceConfig(tmp_path / "unused.tar"),
        normalization=NormalizationConfig(),
        output_dir=output_dir,
    )

    manifest = run_ingestion(config, adapter=StaticAdapter(normalized_frame()))

    assert manifest["source"] == "static_test"
    assert manifest["normalized_rows"] == 1
    assert manifest["cleaned_rows"] == 1
    assert {path.name for path in output_dir.iterdir()} == {
        "normalized.parquet",
        "cleaned.parquet",
        "quality-report.json",
        "ingestion-manifest.json",
    }
    saved_manifest = json.loads((output_dir / "ingestion-manifest.json").read_text())
    report = json.loads((output_dir / "quality-report.json").read_text())
    assert saved_manifest == manifest
    assert report["input_rows"] == 1
    assert len(pd.read_parquet(output_dir / "normalized.parquet")) == 1


def test_run_ingestion_requires_explicit_overwrite(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    config = IngestionConfig(
        source=ArchiveSourceConfig(tmp_path / "unused.tar"),
        normalization=NormalizationConfig(),
        output_dir=output_dir,
    )
    adapter = StaticAdapter(normalized_frame())
    run_ingestion(config, adapter=adapter)

    with pytest.raises(FileExistsError, match="--overwrite"):
        run_ingestion(config, adapter=adapter)

    replacement = run_ingestion(config, adapter=adapter, overwrite=True)
    assert replacement["normalized_rows"] == 1


def test_load_ingestion_output_requires_and_validates_manifest(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    config = IngestionConfig(
        source=ArchiveSourceConfig(tmp_path / "unused.tar"),
        normalization=NormalizationConfig(),
        output_dir=output_dir,
    )
    manifest = run_ingestion(config, adapter=StaticAdapter(normalized_frame()))

    cleaned, loaded_manifest = load_ingestion_output(output_dir)

    assert len(cleaned) == 1
    assert loaded_manifest == manifest
    (output_dir / "ingestion-manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest"):
        load_ingestion_output(output_dir)
