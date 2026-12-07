"""Block manifest of record and checkpointed per-hour block extraction.

A block is three contiguous UTC hours in one region (dataset sampling plan,
sections 5 and 8). Extraction queries one hour partition at a time over one
authenticated connection, writes and checksums each hour before the next
query, and resumes by skipping hours whose checksum still matches.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import resource
import subprocess
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .adapters import (
    TRINO_SOURCE,
    GeographicBounds,
    IngestionResult,
    OpenSkyTrinoAdapter,
    build_state_vectors_query,
)
from .adapters.trino import SECONDS_PER_HOUR, QueryExecutor, TrinoPartition
from .ingestion import (
    OUTPUT_FILENAMES,
    IngestionConfig,
    TrinoSourceConfig,
    _parse_utc_hour,
    _reject_unknown_keys,
    run_ingestion,
)
from .normalize import NormalizationConfig
from .schema import SCHEMA_VERSION

BLOCK_HOURS = 3
SPLITS = ("train", "validation", "test")
ELIGIBLE_YEARS = (2023, 2024)
PILOT_DATE = date(2023, 1, 16)
MAXIMUM_REGION_SPAN_DEG = (6.5, 10.0)  # latitude, longitude (plan section 3)
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class EmptyPartitionError(RuntimeError):
    """An expected OpenSky hour returned no usable rows."""


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


# docs/important_consideration.md, "Known Data Gaps" (UTC start, end).
KNOWN_DATA_GAPS = tuple(
    (_utc(start), _utc(end))
    for start, end in (
        ("2023-01-02 23:00", "2023-01-03 10:00"),
        ("2023-01-18 11:00", "2023-01-23 07:00"),
        ("2023-06-21 13:00", "2023-06-21 22:00"),
        ("2023-11-15 06:00", "2023-11-16 08:00"),
        ("2023-11-20 01:00", "2023-11-20 03:00"),
        ("2023-12-02 08:00", "2023-12-05 03:00"),
        ("2024-05-20 10:00", "2024-05-21 05:00"),
        ("2026-01-02 19:00", "2026-01-03 18:00"),
        ("2026-01-24 08:00", "2026-01-24 17:00"),
    )
)


@dataclass(frozen=True)
class Block:
    block_id: str
    split: str
    region: str
    start_hour: int

    @property
    def hours(self) -> list[int]:
        return [self.start_hour + i * SECONDS_PER_HOUR for i in range(BLOCK_HOURS)]

    @property
    def end_hour(self) -> int:
        return self.start_hour + BLOCK_HOURS * SECONDS_PER_HOUR


@dataclass(frozen=True)
class BlockManifest:
    output_dir: Path
    normalization: NormalizationConfig
    regions: dict[str, GeographicBounds]
    blocks: dict[str, Block]


def load_block_manifest(path: str | Path) -> BlockManifest:
    """Parse and validate the block manifest against plan sections 3–6."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise TypeError("Block manifest must be a YAML mapping")
    _reject_unknown_keys(
        raw,
        {"output_dir", "normalization", "regions", "held_out_regions", "blocks"},
        "root",
    )
    normalization_raw = raw.get("normalization", {})
    _reject_unknown_keys(
        normalization_raw,
        {field.name for field in fields(NormalizationConfig)},
        "normalization",
    )
    regions = {
        name: GeographicBounds(**bounds) for name, bounds in raw["regions"].items()
    }
    for name, bounds in regions.items():
        spans = (
            bounds.max_latitude_deg - bounds.min_latitude_deg,
            bounds.max_longitude_deg - bounds.min_longitude_deg,
        )
        if any(s > cap for s, cap in zip(spans, MAXIMUM_REGION_SPAN_DEG)):
            raise ValueError(f"Region {name} exceeds the 6.5° × 10° size cap")
    held_out = set(raw.get("held_out_regions", []))
    if not held_out <= set(regions):
        raise ValueError("held_out_regions must name defined regions")

    blocks: dict[str, Block] = {}
    for entry in raw["blocks"]:
        _reject_unknown_keys(
            entry, {"id", "split", "region", "start_hour_utc"}, "block"
        )
        block = Block(
            block_id=str(entry["id"]),
            split=entry["split"],
            region=entry["region"],
            start_hour=_parse_utc_hour(
                entry["start_hour_utc"], f"{entry['id']}.start_hour_utc"
            ),
        )
        if block.block_id in blocks:
            raise ValueError(f"Duplicate block id {block.block_id}")
        _validate_block(block, regions, held_out)
        blocks[block.block_id] = block
    _validate_split_dates(list(blocks.values()))

    return BlockManifest(
        output_dir=Path(raw["output_dir"]),
        normalization=NormalizationConfig(**normalization_raw),
        regions=regions,
        blocks=blocks,
    )


def _validate_block(
    block: Block, regions: dict[str, GeographicBounds], held_out: set[str]
) -> None:
    name = block.block_id
    if block.split not in SPLITS:
        raise ValueError(f"{name}: split must be one of {SPLITS}")
    if block.region not in regions:
        raise ValueError(f"{name}: unknown region {block.region}")
    if block.region in held_out and block.split != "test":
        raise ValueError(f"{name}: held-out region {block.region} is test only")
    start = datetime.fromtimestamp(block.start_hour, UTC)
    end = datetime.fromtimestamp(block.end_hour, UTC)
    if start.year not in ELIGIBLE_YEARS:
        raise ValueError(f"{name}: only 2023–2024 is eligible")
    if (end - timedelta(seconds=1)).date() != start.date():
        raise ValueError(f"{name}: block must lie within one UTC date")
    if start.date() == PILOT_DATE:
        raise ValueError(f"{name}: the pilot date is development only")
    for gap_start, gap_end in KNOWN_DATA_GAPS:
        if start < gap_end and gap_start < end:
            raise ValueError(f"{name}: overlaps known data gap {gap_start:%Y-%m-%d}")


def _validate_split_dates(blocks: list[Block]) -> None:
    dates = [datetime.fromtimestamp(b.start_hour, UTC).date() for b in blocks]
    if len(set(dates)) != len(dates):
        raise ValueError("Every block must have its own UTC date")
    by_split = {
        split: [d for d, b in zip(dates, blocks) if b.split == split]
        for split in SPLITS
    }
    for earlier, later in pairwise(SPLITS):
        before, after = by_split[earlier], by_split[later]
        if before and after and max(before) >= min(after):
            raise ValueError(f"All {earlier} dates must precede {later} dates")


def block_queries(manifest: BlockManifest, block_id: str) -> list[str]:
    """Return the exact hour-partitioned SQL the extractor will issue."""
    block = manifest.blocks[block_id]
    region = manifest.regions[block.region]
    return [build_state_vectors_query(hour, region=region) for hour in block.hours]


def extract_block(
    manifest: BlockManifest,
    block_id: str,
    *,
    query_executor: QueryExecutor | None = None,
) -> dict[str, Any]:
    """Extract one block hour by hour, then write standard ingestion output."""
    block = manifest.blocks[block_id]
    block_dir = manifest.output_dir / block_id
    hour_dir = block_dir / "hours"
    hour_dir.mkdir(parents=True, exist_ok=True)
    queries = dict(zip(block.hours, block_queries(manifest, block_id), strict=True))
    completed = {
        hour: record
        for hour, query in queries.items()
        if (record := _verified_hour(hour_dir, hour, _text_sha256(query)))
    }
    completion_marker = block_dir / "ingestion-manifest.json"
    if completion_marker.is_file() and len(completed) == len(block.hours):
        loaded = _load_completed_block(block_dir, completed)
        if loaded is not None:
            return loaded

    adapter = OpenSkyTrinoAdapter(
        start_hour=block.start_hour,
        end_hour=block.end_hour,
        region=manifest.regions[block.region],
        config=manifest.normalization,
        query_executor=query_executor,
        request_id=block_id,
    )
    code_state = _git_state()
    client_versions = _client_versions()
    for partition in adapter.iter_partitions(skip=completed):
        if partition.raw_rows == 0 or partition.frame.empty:
            raise EmptyPartitionError(
                f"Block {block_id} hour {partition.hour} returned zero rows"
            )
        _write_hour(
            hour_dir,
            partition,
            query=queries[partition.hour],
            region=manifest.regions[block.region],
            code_state=code_state,
            client_versions=client_versions,
        )

    records = []
    for hour in block.hours:
        record = _verified_hour(hour_dir, hour, _text_sha256(queries[hour]))
        if record is None:
            raise RuntimeError(f"Block {block_id} hour {hour} failed verification")
        records.append(record)
    frame = pd.concat(
        [pd.read_parquet(hour_dir / f"{hour}.parquet") for hour in block.hours],
        ignore_index=True,
    )
    result = IngestionResult(
        frame=frame,
        source=TRINO_SOURCE,
        parameters={
            "request_id": block_id,
            "block": asdict(block),
            "start_hour": block.start_hour,
            "end_hour": block.end_hour,
            "partitions": block.hours,
            "partition_rows": {str(r["hour"]): r["raw_rows"] for r in records},
            "partition_sha256": {str(r["hour"]): r["sha256"] for r in records},
            "region": asdict(manifest.regions[block.region]),
            "limit_per_hour": None,
            "normalization": asdict(manifest.normalization),
        },
    )
    config = IngestionConfig(
        source=TrinoSourceConfig(
            start_hour=block.start_hour,
            end_hour=block.end_hour,
            region=manifest.regions[block.region],
            request_id=block_id,
        ),
        normalization=manifest.normalization,
        output_dir=block_dir,
    )
    overwrite = any((block_dir / name).exists() for name in OUTPUT_FILENAMES)
    return run_ingestion(
        config,
        adapter=_CompletedHours(result),
        overwrite=overwrite,
    )


@dataclass(frozen=True)
class _CompletedHours:
    result: IngestionResult

    def ingest(self) -> IngestionResult:
        return self.result


def _write_hour(
    hour_dir: Path,
    partition: TrinoPartition,
    *,
    query: str,
    region: GeographicBounds,
    code_state: dict[str, Any],
    client_versions: dict[str, str],
) -> None:
    hour = partition.hour
    frame = partition.frame
    parquet = hour_dir / f"{hour}.parquet"
    temporary = hour_dir / f".{hour}.parquet.tmp"
    write_started = perf_counter()
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, parquet)
    write_elapsed = perf_counter() - write_started
    record = {
        "attempts": partition.attempts,
        "client_versions": client_versions,
        "code": code_state,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "download_elapsed_s": partition.download_elapsed_s,
        "execute_elapsed_s": partition.execute_elapsed_s,
        "hour": hour,
        "normalized_rows": len(frame),
        "normalization_elapsed_s": partition.normalization_elapsed_s,
        "parquet": parquet.name,
        "peak_memory_bytes": _peak_memory_bytes(),
        "query_elapsed_s": partition.query_elapsed_s,
        "queued_elapsed_s": _milliseconds_as_seconds(
            partition.query_stats.get("queuedTimeMillis")
        ),
        "query_sha256": _text_sha256(query),
        "query_stats": _safe_query_stats(partition.query_stats),
        "raw_rows": partition.raw_rows,
        "region": asdict(region),
        "schema_version": SCHEMA_VERSION,
        "sha256": _sha256(parquet),
        "timestamp_max_s": _optional_float(frame["timestamp_s"].max()),
        "timestamp_min_s": _optional_float(frame["timestamp_s"].min()),
        "total_elapsed_s": (
            partition.query_elapsed_s
            + partition.normalization_elapsed_s
            + write_elapsed
        ),
        "unique_aircraft": int(frame["icao24"].dropna().nunique()),
        "write_elapsed_s": write_elapsed,
    }
    # The record is the hour's completion marker, so it is installed last.
    marker = hour_dir / f"{hour}.json"
    temporary = hour_dir / f".{hour}.json.tmp"
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, marker)


def _verified_hour(
    hour_dir: Path, hour: int, query_sha256: str
) -> dict[str, Any] | None:
    marker = hour_dir / f"{hour}.json"
    parquet = hour_dir / f"{hour}.parquet"
    if not (marker.is_file() and parquet.is_file()):
        return None
    try:
        record: dict[str, Any] = json.loads(marker.read_text())
        parquet_rows = pq.read_metadata(parquet).num_rows
        parquet_sha256 = _sha256(parquet)
    except (json.JSONDecodeError, OSError, pa.ArrowInvalid):
        return None
    valid = (
        record.get("hour") == hour
        and record.get("parquet") == parquet.name
        and record.get("query_sha256") == query_sha256
        and record.get("schema_version") == SCHEMA_VERSION
        and isinstance(record.get("raw_rows"), int)
        and record["raw_rows"] > 0
        and isinstance(record.get("normalized_rows"), int)
        and record["normalized_rows"] > 0
        and record["raw_rows"] == record["normalized_rows"] == parquet_rows
        and record.get("sha256") == parquet_sha256
    )
    return record if valid else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _optional_float(value: Any) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _milliseconds_as_seconds(value: Any) -> float | None:
    return float(value) / 1000 if isinstance(value, (int, float)) else None


def _peak_memory_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _safe_query_stats(stats: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "queryId",
        "state",
        "queuedTimeMillis",
        "elapsedTimeMillis",
        "cpuTimeMillis",
        "wallTimeMillis",
        "processedRows",
        "processedBytes",
        "peakMemoryBytes",
    }
    return {
        key: value
        for key, value in stats.items()
        if key in allowed and isinstance(value, (str, int, float, bool, type(None)))
    }


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def _client_versions() -> dict[str, str]:
    versions = {}
    for distribution in ("pandas", "pyopensky", "trino"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "unknown"
    return versions


def _load_completed_block(
    block_dir: Path, records: dict[int, dict[str, Any]]
) -> dict[str, Any] | None:
    if not all((block_dir / name).is_file() for name in OUTPUT_FILENAMES):
        return None
    try:
        json.loads((block_dir / "quality-report.json").read_text())
        manifest = json.loads((block_dir / "ingestion-manifest.json").read_text())
        normalized_rows = pq.read_metadata(
            block_dir / "normalized.parquet"
        ).num_rows
        cleaned_rows = pq.read_metadata(block_dir / "cleaned.parquet").num_rows
    except (json.JSONDecodeError, OSError, ValueError, pa.ArrowInvalid):
        return None
    expected_rows = sum(record["normalized_rows"] for record in records.values())
    expected_hashes = {
        str(hour): record["sha256"] for hour, record in records.items()
    }
    valid = (
        manifest.get("normalized_rows") == normalized_rows == expected_rows
        and manifest.get("cleaned_rows") == cleaned_rows
        and manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("source_parameters", {}).get("partition_sha256")
        == expected_hashes
        and manifest.get("outputs") == {name: name for name in OUTPUT_FILENAMES}
    )
    return manifest if valid else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract one block of hours.")
    parser.add_argument("--manifest", type=Path, default=Path("configs/blocks.yaml"))
    parser.add_argument("--block", required=True, help="one block id, e.g. T1")
    parser.add_argument(
        "--print-queries",
        action="store_true",
        help="print the block's SQL and exit without connecting",
    )
    args = parser.parse_args()
    manifest = load_block_manifest(args.manifest)
    if args.block not in manifest.blocks:
        parser.error(f"unknown block {args.block}")
    if args.print_queries:
        print("\n\n".join(block_queries(manifest, args.block)))
        return
    completion_marker = manifest.output_dir / args.block / "ingestion-manifest.json"
    try:
        previous_run_id = json.loads(completion_marker.read_text()).get("run_id")
    except (json.JSONDecodeError, OSError):
        previous_run_id = None
    result = extract_block(manifest, args.block)
    if previous_run_id is not None and result.get("run_id") == previous_run_id:
        print(f"Block {args.block} already complete; no queries submitted")
    for hour, rows in result["source_parameters"]["partition_rows"].items():
        print(f"hour {hour}: {rows:,} raw rows")
    print(f"Cleaned rows: {result['cleaned_rows']:,}")
    print(f"Artifacts: {(manifest.output_dir / args.block).resolve()}")


if __name__ == "__main__":
    main()
