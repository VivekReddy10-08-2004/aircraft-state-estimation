from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from aircraft_state_estimation.data.blocks import (
    extract_block,
    load_block_manifest,
)
from aircraft_state_estimation.data.ingestion import load_ingestion_output

ROOT = Path(__file__).resolve().parents[1]
T1_START = 1_675_771_200  # 2023-02-07T12:00Z


def test_tracked_manifest_matches_sampling_plan() -> None:
    manifest = load_block_manifest(ROOT / "configs/blocks.yaml")
    plan = (ROOT / "docs/dataset-sampling-plan.md").read_text()
    table = {
        block_id: int(partition)
        for block_id, partition in re.findall(
            r"^\| ([TVSH]\d+) \| \S+ \| \w+ \| [ABCD] \| (\d+) \|", plan, re.MULTILINE
        )
    }

    assert {b: blk.start_hour for b, blk in manifest.blocks.items()} == table
    counts = pd.Series(
        [(b.split, b.region) for b in manifest.blocks.values()]
    ).value_counts()
    assert counts.to_dict() == {
        ("train", "northeast"): 12,
        ("test", "northeast"): 8,
        ("validation", "northeast"): 4,
        ("test", "great_lakes"): 4,
    }


def _manifest_file(tmp_path: Path, blocks: list[dict[str, str]]) -> Path:
    raw = {
        "output_dir": str(tmp_path / "blocks"),
        "regions": {
            "northeast": {
                "min_latitude_deg": 39.0,
                "max_latitude_deg": 45.5,
                "min_longitude_deg": -76.0,
                "max_longitude_deg": -66.0,
            },
            "great_lakes": {
                "min_latitude_deg": 39.0,
                "max_latitude_deg": 45.5,
                "min_longitude_deg": -90.0,
                "max_longitude_deg": -80.0,
            },
        },
        "held_out_regions": ["great_lakes"],
        "blocks": blocks,
    }
    path = tmp_path / "blocks.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _block(block_id: str, start: str, split: str = "train", region: str = "northeast"):
    return {"id": block_id, "split": split, "region": region, "start_hour_utc": start}


@pytest.mark.parametrize(
    ("blocks", "error"),
    [
        ([_block("T1", "2023-06-21T12:00:00Z")], "known data gap"),
        ([_block("T1", "2023-01-16T12:00:00Z")], "pilot date"),
        ([_block("T1", "2022-03-01T12:00:00Z")], "2023–2024"),
        ([_block("T1", "2023-03-01T22:00:00Z")], "one UTC date"),
        ([_block("T1", "2023-03-01T12:30:00Z")], "aligned"),
        ([_block("T1", "2023-03-01T12:00:00Z", "test", "great_lakes")], None),
        ([_block("T1", "2023-03-01T12:00:00Z", "train", "great_lakes")], "test only"),
        (
            [
                _block("T1", "2023-03-01T03:00:00Z"),
                _block("T2", "2023-03-01T12:00:00Z"),
            ],
            "own UTC date",
        ),
        (
            [
                _block("T1", "2023-10-01T12:00:00Z"),
                _block("V1", "2023-09-01T12:00:00Z", "validation"),
            ],
            "precede",
        ),
        (
            [
                _block("T1", "2023-03-01T12:00:00Z"),
                _block("T1", "2023-03-02T12:00:00Z"),
            ],
            "Duplicate",
        ),
    ],
)
def test_manifest_rejects_ineligible_blocks(
    tmp_path: Path, blocks: list[dict[str, str]], error: str | None
) -> None:
    path = _manifest_file(tmp_path, blocks)
    if error is None:
        assert len(load_block_manifest(path).blocks) == 1
        return
    with pytest.raises(ValueError, match=error):
        load_block_manifest(path)


def _raw_hour(query: str) -> pd.DataFrame:
    hour = int(re.search(r"hour = (\d+)", query).group(1))  # type: ignore[union-attr]
    return pd.DataFrame(
        {
            "time": [float(hour + 10), float(hour + 20)],
            "icao24": ["abc123", "abc123"],
            "lat": [44.0, 44.01],
            "lon": [-68.0, -68.0],
            "velocity": [200.0, 200.0],
            "heading": [90.0, 90.0],
            "vertrate": [0.0, 0.0],
            "onground": [False, False],
            "lastposupdate": [float(hour + 9), float(hour + 19)],
            "lastcontact": [float(hour + 9), float(hour + 19)],
            "hour": [hour, hour],
            "serials": [[1], [1]],
        }
    )


def _t1_manifest(tmp_path: Path):
    return load_block_manifest(
        _manifest_file(tmp_path, [_block("T1", "2023-02-07T12:00:00Z")])
    )


def test_extract_block_queries_each_hour_partition_and_writes_ingestion_output(
    tmp_path: Path,
) -> None:
    manifest = _t1_manifest(tmp_path)
    queries: list[str] = []

    def execute(query: str) -> pd.DataFrame:
        queries.append(query)
        return _raw_hour(query)

    result = extract_block(manifest, "T1", query_executor=execute)

    assert [
        f"WHERE hour = {T1_START + i * 3600}" in q for i, q in enumerate(queries)
    ] == [True] * 3
    assert all("lat BETWEEN 39.0 AND 45.5" in q for q in queries)
    assert result["normalized_rows"] == 6
    cleaned, loaded = load_ingestion_output(tmp_path / "blocks/T1")
    assert len(cleaned) == loaded["cleaned_rows"]
    assert set(loaded["source_parameters"]["partition_sha256"]) == {
        str(T1_START + i * 3600) for i in range(3)
    }
    with pytest.raises(FileExistsError):
        extract_block(manifest, "T1", query_executor=execute)


def test_failed_hour_resumes_without_requerying_completed_hours(tmp_path: Path) -> None:
    manifest = _t1_manifest(tmp_path)
    first: list[str] = []

    def fail_on_second(query: str) -> pd.DataFrame:
        first.append(query)
        if len(first) == 2:
            raise RuntimeError("authentication expired")
        return _raw_hour(query)

    with pytest.raises(RuntimeError, match="authentication expired"):
        extract_block(manifest, "T1", query_executor=fail_on_second)
    assert not (tmp_path / "blocks/T1/ingestion-manifest.json").exists()
    assert (tmp_path / f"blocks/T1/hours/{T1_START}.json").is_file()

    second: list[str] = []
    extract_block(
        manifest,
        "T1",
        query_executor=lambda q: second.append(q) or _raw_hour(q),
    )
    assert [re.search(r"hour = (\d+)", q).group(1) for q in second] == [  # type: ignore[union-attr]
        str(T1_START + 3600),
        str(T1_START + 7200),
    ]


def test_corrupted_hour_is_requeried(tmp_path: Path) -> None:
    manifest = _t1_manifest(tmp_path)
    hours = tmp_path / "blocks/T1/hours"

    def fail_on_third(query: str) -> pd.DataFrame:
        if f"hour = {T1_START + 7200}" in query:
            raise RuntimeError("stop")
        return _raw_hour(query)

    with pytest.raises(RuntimeError):
        extract_block(manifest, "T1", query_executor=fail_on_third)
    (hours / f"{T1_START}.parquet").write_bytes(b"corrupted")

    requeried: list[str] = []
    extract_block(
        manifest,
        "T1",
        query_executor=lambda q: requeried.append(q) or _raw_hour(q),
    )
    assert len(requeried) == 2
    assert f"hour = {T1_START}" in requeried[0]
