from __future__ import annotations

import bz2
import gzip
import io
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from aircraft_state_estimation.data.adapters import (
    ARCHIVE_SOURCE,
    OpenSkyArchiveAdapter,
)


def raw_frame(timestamp: float = 100.0, icao24: str = "abc123") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [timestamp],
            "icao24": [icao24],
            "lat": [44.0],
            "lon": [-68.0],
            "velocity": [200.0],
            "heading": [90.0],
            "vertrate": [1.0],
            "onground": [False],
            "lastposupdate": [timestamp - 1],
            "lastcontact": [timestamp - 1],
        }
    )


def write_archive(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, mode="w") as archive:
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))


@pytest.mark.parametrize(
    ("member_name", "encode"),
    [
        ("states.csv", lambda value: value),
        ("states.csv.gz", gzip.compress),
        ("states.csv.bz2", bz2.compress),
    ],
)
def test_archive_adapter_reads_supported_members(
    tmp_path: Path,
    member_name: str,
    encode: object,
) -> None:
    archive_path = tmp_path / "states.csv.tar"
    csv_bytes = raw_frame().to_csv(index=False).encode()
    encoded = encode(csv_bytes)  # type: ignore[operator]
    write_archive(archive_path, {f"nested/{member_name}": encoded})

    result = OpenSkyArchiveAdapter(archive_path).ingest()

    assert result.source == ARCHIVE_SOURCE
    assert len(result.frame) == 1
    assert result.frame.loc[0, "source"] == ARCHIVE_SOURCE
    assert result.frame.loc[0, "source_file"] == archive_path.name
    assert result.frame.loc[0, "source_member"] == f"nested/{member_name}"
    assert result.parameters["archive_path"] == str(archive_path.resolve())
    assert result.parameters["input_filename"] == archive_path.name
    assert result.parameters["file_size_bytes"] == archive_path.stat().st_size


def test_archive_adapter_concatenates_members_and_records_row_limit(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "multiple.tar"
    first = raw_frame(100.0, "abc123").to_csv(index=False).encode()
    second = raw_frame(200.0, "def456").to_csv(index=False).encode()
    write_archive(
        archive_path,
        {"first.csv": first, "second.csv.gz": gzip.compress(second)},
    )

    result = OpenSkyArchiveAdapter(
        archive_path,
        read_csv_options={"nrows": 1},
    ).ingest()

    assert result.frame["icao24"].tolist() == ["abc123", "def456"]
    assert result.parameters["development_nrows_per_member"] == 1
    assert result.parameters["read_csv_options"] == {"nrows": 1}


def test_archive_adapter_rejects_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.tar"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        OpenSkyArchiveAdapter(missing).ingest()


def test_archive_adapter_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a file"):
        OpenSkyArchiveAdapter(tmp_path).ingest()


def test_archive_adapter_rejects_tar_without_csv(tmp_path: Path) -> None:
    archive_path = tmp_path / "empty.tar"
    write_archive(archive_path, {"README.txt": b"no state vectors"})

    with pytest.raises(FileNotFoundError, match="No CSV member"):
        OpenSkyArchiveAdapter(archive_path).ingest()


def test_archive_adapter_rejects_invalid_tar(tmp_path: Path) -> None:
    archive_path = tmp_path / "invalid.tar"
    archive_path.write_text("not a tar archive")

    with pytest.raises(tarfile.ReadError):
        OpenSkyArchiveAdapter(archive_path).ingest()
