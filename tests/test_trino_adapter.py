from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest

from aircraft_state_estimation.data.adapters import (
    TRINO_SOURCE,
    GeographicBounds,
    OpenSkyTrinoAdapter,
    build_state_vectors_query,
)

HOUR = 1_642_402_800


def raw_trino_frame(hour: int = HOUR) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [float(hour + 10)],
            "icao24": ["abc123"],
            "lat": [44.0],
            "lon": [-68.0],
            "velocity": [200.0],
            "heading": [90.0],
            "vertrate": [1.0],
            "onground": [False],
            "lastposupdate": [float(hour + 9)],
            "lastcontact": [float(hour + 9)],
            "hour": [hour],
            "serials": [[1, 2]],
        }
    )


def test_query_is_pruned_to_one_literal_hour_and_selected_columns() -> None:
    query = build_state_vectors_query(HOUR)

    assert f"WHERE hour = {HOUR}" in query
    assert "SELECT *" not in query
    assert "FROM state_vectors_data4" in query
    assert "lat BETWEEN" not in query


def test_query_adds_region_and_positive_limit() -> None:
    region = GeographicBounds(39.0, 45.5, -76.0, -66.0)

    query = build_state_vectors_query(HOUR, region=region, limit=100)

    assert "lat BETWEEN 39.0 AND 45.5" in query
    assert "lon BETWEEN -76.0 AND -66.0" in query
    assert query.endswith("LIMIT 100")


@pytest.mark.parametrize("limit", [0, -1])
def test_query_rejects_nonpositive_limit(limit: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        build_state_vectors_query(HOUR, limit=limit)


def test_adapter_executes_partitions_sequentially_and_normalizes() -> None:
    calls: list[str] = []

    def execute(query: str) -> pd.DataFrame:
        calls.append(query)
        hour = HOUR if len(calls) == 1 else HOUR + 3600
        return raw_trino_frame(hour)

    result = OpenSkyTrinoAdapter(
        start_hour=HOUR,
        end_hour=HOUR + 7200,
        query_executor=execute,
        request_id="test-run",
    ).ingest()

    assert len(calls) == 2
    assert f"hour = {HOUR}" in calls[0]
    assert f"hour = {HOUR + 3600}" in calls[1]
    assert result.source == TRINO_SOURCE
    assert len(result.frame) == 2
    assert result.frame["source"].eq(TRINO_SOURCE).all()
    assert result.frame["source_file"].tolist() == [
        f"test-run:{HOUR}",
        f"test-run:{HOUR + 3600}",
    ]
    assert result.parameters["partition_rows"] == {
        str(HOUR): 1,
        str(HOUR + 3600): 1,
    }


def test_adapter_propagates_failure_without_returning_partial_result() -> None:
    calls = 0

    def execute(query: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Trino unavailable")
        return raw_trino_frame()

    adapter = OpenSkyTrinoAdapter(
        start_hour=HOUR,
        end_hour=HOUR + 7200,
        query_executor=execute,
    )

    with pytest.raises(RuntimeError, match="Trino unavailable"):
        adapter.ingest()
    assert calls == 2


def test_adapter_accepts_an_empty_partition() -> None:
    execute: Callable[[str], pd.DataFrame] = lambda query: pd.DataFrame()

    result = OpenSkyTrinoAdapter(
        start_hour=HOUR,
        end_hour=HOUR + 3600,
        query_executor=execute,
    ).ingest()

    assert result.frame.empty
    assert result.parameters["partition_rows"] == {str(HOUR): 0}


@pytest.mark.parametrize(
    ("start", "end", "error"),
    [
        (HOUR + 1, HOUR + 3600, "UTC-hour-aligned"),
        (HOUR, HOUR, "later than"),
        (HOUR, HOUR - 3600, "later than"),
    ],
)
def test_adapter_rejects_invalid_partition_range(
    start: int,
    end: int,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        OpenSkyTrinoAdapter(start_hour=start, end_hour=end)


def test_geographic_bounds_are_validated() -> None:
    with pytest.raises(ValueError, match="Latitude"):
        GeographicBounds(50.0, 40.0, -76.0, -66.0)


def test_iter_partitions_queries_next_hour_only_after_previous_is_consumed() -> None:
    calls: list[str] = []

    def execute(query: str) -> pd.DataFrame:
        calls.append(query)
        return raw_trino_frame()

    partitions = OpenSkyTrinoAdapter(
        start_hour=HOUR, end_hour=HOUR + 10800, query_executor=execute
    ).iter_partitions(skip={HOUR + 3600})

    hour, rows, frame = next(partitions)
    assert (hour, rows, len(frame), len(calls)) == (HOUR, 1, 1, 1)
    assert [hour for hour, _, _ in partitions] == [HOUR + 7200]
    assert f"hour = {HOUR + 7200}" in calls[1] and len(calls) == 2
