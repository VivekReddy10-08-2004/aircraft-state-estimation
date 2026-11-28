from __future__ import annotations

import gzip
import io
import tarfile
from pathlib import Path

import pandas as pd

from aircraft_state_estimation.data.adapters import (
    OpenSkyArchiveAdapter,
    OpenSkyTrinoAdapter,
)
from aircraft_state_estimation.data.schema import CANONICAL_COLUMNS, QUALITY_FLAGS

HOUR = 1_642_402_800
PROVENANCE_COLUMNS = {"source", "source_file", "source_member"}


def raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [float(HOUR + 10)],
            "icao24": [" ABC123 "],
            "lat": [44.0],
            "lon": [-68.0],
            "velocity": [200.0],
            "heading": [361.0],
            "vertrate": [1.0],
            "callsign": [" TEST1 "],
            "onground": [False],
            "alert": [False],
            "spi": [False],
            "squawk": ["0123"],
            "baroaltitude": [1000.0],
            "geoaltitude": [1010.0],
            "lastposupdate": [float(HOUR + 9)],
            "lastcontact": [float(HOUR + 9)],
        }
    )


def write_archive(path: Path, frame: pd.DataFrame) -> None:
    content = gzip.compress(frame.to_csv(index=False).encode())
    with tarfile.open(path, mode="w") as archive:
        member = tarfile.TarInfo("nested/states.csv.gz")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))


def test_archive_and_trino_adapters_have_scientific_field_parity(
    tmp_path: Path,
) -> None:
    raw = raw_frame()
    archive_path = tmp_path / "states.tar"
    write_archive(archive_path, raw)

    archive = OpenSkyArchiveAdapter(archive_path).ingest().frame
    trino_raw = raw.assign(hour=HOUR, serials=[[1, 2]])
    trino = OpenSkyTrinoAdapter(
        start_hour=HOUR,
        end_hour=HOUR + 3600,
        query_executor=lambda query: trino_raw,
        request_id="parity-test",
    ).ingest().frame

    comparison_columns = [
        column
        for column in (*CANONICAL_COLUMNS, *QUALITY_FLAGS)
        if column not in PROVENANCE_COLUMNS
    ]
    pd.testing.assert_frame_equal(
        archive.loc[:, comparison_columns],
        trino.loc[:, comparison_columns],
        check_like=False,
    )
