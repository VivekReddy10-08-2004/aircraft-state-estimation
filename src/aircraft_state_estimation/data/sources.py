"""Source adapters that feed the shared state-vector normalizer."""

from __future__ import annotations

import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .normalize import NormalizationConfig, normalize_state_vectors

CSV_MEMBER_SUFFIXES = (".csv", ".csv.gz", ".csv.bz2")
IDENTIFIER_DTYPES = {
    "icao24": "string",
    "callsign": "string",
    "squawk": "string",
}


def load_opensky_archive(
    archive_path: str | Path,
    *,
    config: NormalizationConfig | None = None,
    read_csv_options: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read and normalize every CSV member in an OpenSky TAR archive."""
    path = Path(archive_path)
    options = dict(read_csv_options or {})
    configured_dtypes = options.get("dtype", {})
    if not isinstance(configured_dtypes, Mapping):
        raise TypeError("read_csv_options['dtype'] must be a mapping")
    options["dtype"] = {**IDENTIFIER_DTYPES, **configured_dtypes}
    frames: list[pd.DataFrame] = []

    with tarfile.open(path, mode="r:*") as archive:
        members = [
            member
            for member in archive.getmembers()
            if member.isfile()
            and member.name.lower().endswith(CSV_MEMBER_SUFFIXES)
        ]
        if not members:
            raise FileNotFoundError(f"No CSV member found inside {path}")

        for member in members:
            stream = archive.extractfile(member)
            if stream is None:
                raise OSError(f"Could not read {member.name!r} from {path}")
            compression = _member_compression(member.name)
            raw = pd.read_csv(stream, compression=compression, **options)
            frames.append(
                normalize_state_vectors(
                    raw,
                    source="opensky_public_archive",
                    source_file=path.name,
                    source_member=member.name,
                    config=config,
                )
            )

    return pd.concat(frames, ignore_index=True)


def normalize_trino_result(
    frame: pd.DataFrame,
    *,
    query_id: str | None = None,
    config: NormalizationConfig | None = None,
) -> pd.DataFrame:
    """Normalize a DataFrame returned by a Trino state-vector query."""
    return normalize_state_vectors(
        frame,
        source="opensky_trino",
        source_file=query_id,
        config=config,
    )


def _member_compression(member_name: str) -> str | None:
    lower = member_name.lower()
    if lower.endswith(".csv.gz"):
        return "gzip"
    if lower.endswith(".csv.bz2"):
        return "bz2"
    return None
