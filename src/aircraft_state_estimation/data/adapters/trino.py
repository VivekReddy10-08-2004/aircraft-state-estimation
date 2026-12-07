"""Partition-safe adapter for OpenSky historical state vectors in Trino."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import CancelledError, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass, field
from functools import partial
from math import isfinite
from time import perf_counter
from typing import Any

import pandas as pd

from ..normalize import NormalizationConfig
from ..sources import normalize_trino_result
from .base import IngestionResult

TRINO_SOURCE = "opensky_trino"
SECONDS_PER_HOUR = 3600
TRINO_COLUMNS = (
    "time",
    "icao24",
    "lat",
    "lon",
    "velocity",
    "heading",
    "vertrate",
    "callsign",
    "onground",
    "alert",
    "spi",
    "squawk",
    "baroaltitude",
    "geoaltitude",
    "lastposupdate",
    "lastcontact",
    "serials",
    "hour",
)

QueryExecutor = Callable[[str], pd.DataFrame]
QUERY_ACTION_LIMIT_S = 300.0
MAX_QUEUE_ATTEMPTS = 3
QUEUE_BACKOFF_INITIAL_S = 2.0
CANCEL_GRACE_S = 10.0


class TrinoQueryTimeoutError(RuntimeError):
    """A live query did not finish before the five-minute action point."""


class TrinoQueryTooSlowError(RuntimeError):
    """A completed query exceeded the five-minute action point."""


@dataclass(frozen=True)
class TrinoPartition:
    hour: int
    raw_rows: int
    frame: pd.DataFrame
    attempts: int
    query_elapsed_s: float
    execute_elapsed_s: float
    download_elapsed_s: float
    normalization_elapsed_s: float
    query_stats: dict[str, Any]


@dataclass(frozen=True)
class _RawQueryResult:
    frame: pd.DataFrame
    attempts: int
    query_elapsed_s: float
    execute_elapsed_s: float
    download_elapsed_s: float
    query_stats: dict[str, Any]


@dataclass(frozen=True)
class GeographicBounds:
    """Inclusive WGS84 bounding box used to reduce a partition scan."""

    min_latitude_deg: float
    max_latitude_deg: float
    min_longitude_deg: float
    max_longitude_deg: float

    def __post_init__(self) -> None:
        values = (
            self.min_latitude_deg,
            self.max_latitude_deg,
            self.min_longitude_deg,
            self.max_longitude_deg,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("Geographic bounds must be finite")
        if not -90 <= self.min_latitude_deg < self.max_latitude_deg <= 90:
            raise ValueError("Latitude bounds must be ordered within [-90, 90]")
        if not -180 <= self.min_longitude_deg < self.max_longitude_deg <= 180:
            raise ValueError("Longitude bounds must be ordered within [-180, 180]")


def build_state_vectors_query(
    hour: int,
    *,
    region: GeographicBounds | None = None,
    limit: int | None = None,
) -> str:
    """Build a query for exactly one UTC-hour partition."""
    _validate_partition_hour(hour, "hour")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    columns = ",\n    ".join(TRINO_COLUMNS)
    predicates = [f"hour = {hour}"]
    if region is not None:
        predicates.extend(
            (
                (
                    f"lat BETWEEN {region.min_latitude_deg} "
                    f"AND {region.max_latitude_deg}"
                ),
                (
                    f"lon BETWEEN {region.min_longitude_deg} "
                    f"AND {region.max_longitude_deg}"
                ),
            )
        )
    where = "\n  AND ".join(predicates)
    limit_clause = f"\nLIMIT {limit}" if limit is not None else ""
    return (
        f"SELECT\n    {columns}\nFROM state_vectors_data4\nWHERE {where}{limit_clause}"
    )


@dataclass(frozen=True)
class OpenSkyTrinoAdapter:
    """Retrieve sequential hour partitions and normalize them consistently."""

    start_hour: int
    end_hour: int
    region: GeographicBounds | None = None
    limit_per_hour: int | None = None
    config: NormalizationConfig = field(default_factory=NormalizationConfig)
    query_executor: QueryExecutor | None = field(default=None, repr=False)
    request_id: str | None = None

    def __post_init__(self) -> None:
        _validate_partition_hour(self.start_hour, "start_hour")
        _validate_partition_hour(self.end_hour, "end_hour")
        if self.end_hour <= self.start_hour:
            raise ValueError("end_hour must be later than start_hour")
        if self.limit_per_hour is not None and self.limit_per_hour <= 0:
            raise ValueError("limit_per_hour must be positive")
        if self.request_id is not None and not self.request_id.strip():
            raise ValueError("request_id must be non-empty when provided")

    def ingest(self) -> IngestionResult:
        """Execute one query per partition, sequentially, then normalize."""
        partitions = list(self.iter_partitions())
        frame = pd.concat([part.frame for part in partitions], ignore_index=True)
        parameters: dict[str, object] = {
            "request_id": self._request_id,
            "start_hour": self.start_hour,
            "end_hour": self.end_hour,
            "partitions": self.hours,
            "partition_rows": {
                str(part.hour): part.raw_rows for part in partitions
            },
            "region": asdict(self.region) if self.region is not None else None,
            "limit_per_hour": self.limit_per_hour,
            "normalization": asdict(self.config),
        }
        return IngestionResult(
            frame=frame,
            source=TRINO_SOURCE,
            parameters=parameters,
        )

    def iter_partitions(
        self, *, skip: Collection[int] = ()
    ) -> Iterator[TrinoPartition]:
        """Yield one timed, normalized partition at a time.

        Each query runs only after the previous hour was consumed, so a caller
        can persist an hour before the next query starts. Hours in ``skip`` are
        never queried.
        """
        hours = [hour for hour in self.hours if hour not in skip]
        if not hours:
            return
        queries = [
            build_state_vectors_query(
                hour,
                region=self.region,
                limit=self.limit_per_hour,
            )
            for hour in hours
        ]
        if self.query_executor is None:
            raw_results = self._execute_live_sequentially(queries)
        else:
            query_executor = self.query_executor
            raw_results = (
                _execute_with_queue_retry(partial(query_executor, query))
                for query in queries
            )
        for hour, raw_result in zip(hours, raw_results, strict=True):
            prepared = _prepare_raw_frame(raw_result.frame)
            normalization_started = perf_counter()
            normalized = normalize_trino_result(
                prepared,
                query_id=f"{self._request_id}:{hour}",
                config=self.config,
            )
            yield TrinoPartition(
                hour=hour,
                raw_rows=len(prepared),
                frame=normalized,
                attempts=raw_result.attempts,
                query_elapsed_s=raw_result.query_elapsed_s,
                execute_elapsed_s=raw_result.execute_elapsed_s,
                download_elapsed_s=raw_result.download_elapsed_s,
                normalization_elapsed_s=perf_counter() - normalization_started,
                query_stats=raw_result.query_stats,
            )
            if raw_result.query_elapsed_s > QUERY_ACTION_LIMIT_S:
                raise TrinoQueryTooSlowError(
                    f"Partition {hour} completed in "
                    f"{raw_result.query_elapsed_s:.1f}s; stop and investigate"
                )

    @property
    def hours(self) -> list[int]:
        return list(range(self.start_hour, self.end_hour, SECONDS_PER_HOUR))

    @property
    def _request_id(self) -> str:
        return self.request_id or f"state-vectors-{self.start_hour}-{self.end_hour}"

    @staticmethod
    def _execute_live_sequentially(
        queries: list[str],
    ) -> Iterator[_RawQueryResult]:
        """Use one browser-authenticated connection for sequential requests."""
        from pyopensky.trino import Trino

        client = Trino()
        with client.connect() as connection:
            driver_connection = connection.connection.driver_connection
            if driver_connection is None:
                raise RuntimeError("Trino driver connection is unavailable")
            for query in queries:
                yield _execute_with_queue_retry(
                    partial(
                        _run_driver_query,
                        driver_connection,
                        query,
                    )
                )


def _execute_with_queue_retry(
    execute: Callable[[], pd.DataFrame | _RawQueryResult],
) -> _RawQueryResult:
    started = perf_counter()
    for attempt in range(1, MAX_QUEUE_ATTEMPTS + 1):
        try:
            value = execute()
        except Exception as error:
            if (
                _trino_error_name(error) != "QUERY_QUEUE_FULL"
                or attempt == MAX_QUEUE_ATTEMPTS
            ):
                raise
            time.sleep(QUEUE_BACKOFF_INITIAL_S * 2 ** (attempt - 1))
            continue
        elapsed = perf_counter() - started
        if isinstance(value, _RawQueryResult):
            return _RawQueryResult(
                frame=value.frame,
                attempts=attempt,
                query_elapsed_s=elapsed,
                execute_elapsed_s=value.execute_elapsed_s,
                download_elapsed_s=value.download_elapsed_s,
                query_stats=value.query_stats,
            )
        return _RawQueryResult(
            frame=value,
            attempts=attempt,
            query_elapsed_s=elapsed,
            execute_elapsed_s=elapsed,
            download_elapsed_s=0.0,
            query_stats={},
        )
    raise AssertionError("queue retry loop did not return or raise")


def _run_driver_query(driver_connection: Any, query: str) -> _RawQueryResult:
    return _run_cursor_query(
        driver_connection.cursor(), query, timeout_s=QUERY_ACTION_LIMIT_S
    )


def _run_cursor_query(cursor: Any, query: str, *, timeout_s: float) -> _RawQueryResult:
    """Execute and fetch on one worker so the caller can cancel at five minutes."""

    def execute_and_fetch() -> tuple[pd.DataFrame, float, float, dict[str, Any]]:
        try:
            execute_started = perf_counter()
            cursor.execute(query)
            execute_elapsed = perf_counter() - execute_started
            download_started = perf_counter()
            rows = cursor.fetchall()
            download_elapsed = perf_counter() - download_started
            columns = [item[0] for item in (cursor.description or ())]
            return (
                pd.DataFrame.from_records(rows, columns=columns),
                execute_elapsed,
                download_elapsed,
                dict(cursor.stats or {}),
            )
        finally:
            cursor.close()

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(execute_and_fetch)
    try:
        frame, execute_elapsed, download_elapsed, stats = future.result(
            timeout=timeout_s
        )
    except FutureTimeoutError as error:
        cursor.cancel()
        try:
            future.exception(timeout=CANCEL_GRACE_S)
        except (CancelledError, FutureTimeoutError):
            pass
        raise TrinoQueryTimeoutError(
            f"Trino query exceeded {timeout_s:.0f}s and cancellation was requested"
        ) from error
    except KeyboardInterrupt:
        cursor.cancel()
        raise
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return _RawQueryResult(
        frame=frame,
        attempts=1,
        query_elapsed_s=execute_elapsed + download_elapsed,
        execute_elapsed_s=execute_elapsed,
        download_elapsed_s=download_elapsed,
        query_stats=stats,
    )


def _trino_error_name(error: Exception) -> str | None:
    original = getattr(error, "orig", error)
    value = getattr(original, "error_name", None)
    return value if isinstance(value, str) else None


def _validate_partition_hour(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer Unix timestamp")
    if value < 0 or value % SECONDS_PER_HOUR != 0:
        raise ValueError(f"{name} must be a UTC-hour-aligned Unix timestamp")


def _prepare_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Trino query executor must return a pandas DataFrame")
    if frame.empty:
        return frame.reindex(columns=TRINO_COLUMNS)
    return frame
