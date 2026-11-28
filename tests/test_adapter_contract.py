from __future__ import annotations

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from aircraft_state_estimation.data.adapters import (
    IngestionResult,
    StateVectorAdapter,
)


class FakeAdapter:
    def __init__(self, result: IngestionResult) -> None:
        self.result = result

    def ingest(self) -> IngestionResult:
        return self.result


def consume_adapter(adapter: StateVectorAdapter) -> IngestionResult:
    """Exercise structural typing without coupling to a concrete source."""
    return adapter.ingest()


def test_ingestion_result_retains_frame_and_parameters() -> None:
    frame = pd.DataFrame({"timestamp_s": [1.0]})
    parameters: dict[str, object] = {"path": "sample.csv.tar", "nrows": 1}

    result = IngestionResult(
        frame=frame,
        source="test_source",
        parameters=parameters,
    )

    assert result.frame is frame
    assert result.source == "test_source"
    assert result.parameters is parameters


def test_ingestion_result_is_frozen() -> None:
    result = IngestionResult(
        frame=pd.DataFrame(),
        source="test_source",
        parameters={},
    )

    with pytest.raises(FrozenInstanceError):
        result.source = "different_source"  # type: ignore[misc]


def test_adapter_protocol_is_satisfied_structurally() -> None:
    expected = IngestionResult(
        frame=pd.DataFrame({"icao24": ["abc123"]}),
        source="fake",
        parameters={"fixture": True},
    )

    actual = consume_adapter(FakeAdapter(expected))

    assert actual is expected
