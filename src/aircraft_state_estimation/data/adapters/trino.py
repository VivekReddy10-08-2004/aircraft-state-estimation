"""Partition-safe adapter for OpenSky historical state vectors in Trino."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from dataclasses import asdict, dataclass, field
from math import isfinite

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
        frame = pd.concat([part for _, _, part in partitions], ignore_index=True)
        parameters: dict[str, object] = {
            "request_id": self._request_id,
            "start_hour": self.start_hour,
            "end_hour": self.end_hour,
            "partitions": self.hours,
            "partition_rows": {str(hour): rows for hour, rows, _ in partitions},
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
    ) -> Iterator[tuple[int, int, pd.DataFrame]]:
        """Yield (hour, raw rows, normalized frame) one partition at a time.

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
        raw_frames = (
            self._execute_live_sequentially(queries)
            if self.query_executor is None
            else map(self.query_executor, queries)
        )
        for hour, raw in zip(hours, raw_frames, strict=True):
            prepared = _prepare_raw_frame(raw)
            yield (
                hour,
                len(prepared),
                normalize_trino_result(
                    prepared,
                    query_id=f"{self._request_id}:{hour}",
                    config=self.config,
                ),
            )

    @property
    def hours(self) -> list[int]:
        return list(range(self.start_hour, self.end_hour, SECONDS_PER_HOUR))

    @property
    def _request_id(self) -> str:
        return self.request_id or f"state-vectors-{self.start_hour}-{self.end_hour}"

    @staticmethod
    def _execute_live_sequentially(queries: list[str]) -> Iterator[pd.DataFrame]:
        """Use one browser-authenticated connection for sequential requests."""
        from pyopensky.trino import Trino
        from sqlalchemy import text

        client = Trino()
        with client.connect() as connection:
            for query in queries:
                result = connection.execute(text(query))
                yield pd.DataFrame.from_records(
                    result.fetchall(),
                    columns=list(result.keys()),
                )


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
