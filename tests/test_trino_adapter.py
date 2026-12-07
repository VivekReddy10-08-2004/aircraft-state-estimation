from __future__ import annotations

import threading
from collections.abc import Callable

import pandas as pd
import pytest

from aircraft_state_estimation.data.adapters import (
    TRINO_SOURCE,
    GeographicBounds,
    OpenSkyTrinoAdapter,
    build_state_vectors_query,
)
from aircraft_state_estimation.data.adapters import trino as trino_module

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

    partition = next(partitions)
    assert (
        partition.hour,
        partition.raw_rows,
        len(partition.frame),
        len(calls),
    ) == (HOUR, 1, 1, 1)
    assert [partition.hour for partition in partitions] == [HOUR + 7200]
    assert f"hour = {HOUR + 7200}" in calls[1] and len(calls) == 2


class _TrinoFailure(RuntimeError):
    def __init__(self, error_name: str):
        self.error_name = error_name
        super().__init__(error_name)


def test_queue_full_is_the_only_retried_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    sleeps: list[float] = []

    def execute(query: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise _TrinoFailure("QUERY_QUEUE_FULL")
        return raw_trino_frame()

    monkeypatch.setattr(trino_module.time, "sleep", sleeps.append)
    partition = next(
        OpenSkyTrinoAdapter(
            start_hour=HOUR,
            end_hour=HOUR + 3600,
            query_executor=execute,
        ).iter_partitions()
    )

    assert (calls, sleeps, partition.attempts) == (3, [2.0, 4.0], 3)


def test_queue_full_retry_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def execute(query: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise _TrinoFailure("QUERY_QUEUE_FULL")

    monkeypatch.setattr(trino_module.time, "sleep", lambda seconds: None)
    with pytest.raises(_TrinoFailure, match="QUERY_QUEUE_FULL"):
        next(
            OpenSkyTrinoAdapter(
                start_hour=HOUR,
                end_hour=HOUR + 3600,
                query_executor=execute,
            ).iter_partitions()
        )
    assert calls == 3


def test_live_queue_retry_opens_a_fresh_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Cursor:
        def __init__(self, number: int) -> None:
            self.number = number
            self.description = [("value",)]
            self.stats: dict[str, object] = {}
            self.closed = False

        def execute(self, query: str) -> None:
            if self.number == 1:
                raise _TrinoFailure("QUERY_QUEUE_FULL")

        def fetchall(self) -> list[tuple[int]]:
            return [(1,)]

        def close(self) -> None:
            self.closed = True

    class DriverConnection:
        def __init__(self) -> None:
            self.cursors: list[Cursor] = []

        def cursor(self) -> Cursor:
            cursor = Cursor(len(self.cursors) + 1)
            self.cursors.append(cursor)
            return cursor

    driver = DriverConnection()
    monkeypatch.setattr(trino_module.time, "sleep", lambda seconds: None)

    result = trino_module._execute_with_queue_retry(
        lambda: trino_module._run_driver_query(driver, "SELECT 1")
    )

    assert result.attempts == 2
    assert len(driver.cursors) == 2
    assert all(cursor.closed for cursor in driver.cursors)


@pytest.mark.parametrize("error_name", ["AUTHENTICATION_FAILED", "EXCEEDED_SCAN_LIMIT"])
def test_non_queue_trino_failure_is_not_retried(error_name: str) -> None:
    calls = 0

    def execute(query: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise _TrinoFailure(error_name)

    with pytest.raises(_TrinoFailure, match=error_name):
        next(
            OpenSkyTrinoAdapter(
                start_hour=HOUR,
                end_hour=HOUR + 3600,
                query_executor=execute,
            ).iter_partitions()
        )
    assert calls == 1


def test_completed_slow_partition_is_yielded_before_extraction_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trino_module, "QUERY_ACTION_LIMIT_S", -1.0)
    partitions = OpenSkyTrinoAdapter(
        start_hour=HOUR,
        end_hour=HOUR + 7200,
        query_executor=lambda query: raw_trino_frame(),
    ).iter_partitions()

    assert next(partitions).hour == HOUR
    with pytest.raises(trino_module.TrinoQueryTooSlowError, match="stop"):
        next(partitions)


def test_live_cursor_is_cancelled_at_the_action_limit() -> None:
    class BlockingCursor:
        description = None

        def __init__(self) -> None:
            self.stats: dict[str, object] = {}
            self.cancelled = threading.Event()

        def execute(self, query: str) -> None:
            if self.cancelled.wait(timeout=1):
                raise RuntimeError("cancelled")

        def fetchall(self) -> list[object]:
            return []

        def cancel(self) -> None:
            self.cancelled.set()

        def close(self) -> None:
            pass

    cursor = BlockingCursor()
    with pytest.raises(trino_module.TrinoQueryTimeoutError, match="cancellation"):
        trino_module._run_cursor_query(cursor, "SELECT 1", timeout_s=0.01)
    assert cursor.cancelled.is_set()


def test_live_cursor_is_cancelled_on_keyboard_interrupt() -> None:
    class InterruptedCursor:
        description = None

        def __init__(self) -> None:
            self.stats: dict[str, object] = {}
            self.cancelled = False

        def execute(self, query: str) -> None:
            raise KeyboardInterrupt

        def fetchall(self) -> list[object]:
            return []

        def cancel(self) -> None:
            self.cancelled = True

        def close(self) -> None:
            pass

    cursor = InterruptedCursor()
    with pytest.raises(KeyboardInterrupt):
        trino_module._run_cursor_query(cursor, "SELECT 1", timeout_s=1)
    assert cursor.cancelled
