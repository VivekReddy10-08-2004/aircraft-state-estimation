"""Interfaces shared by state-vector source adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class IngestionResult:
    """Normalized observations and reproducibility metadata from one source."""

    frame: pd.DataFrame
    source: str
    parameters: dict[str, object]


class StateVectorAdapter(Protocol):
    """Structural interface implemented by every state-vector source."""

    def ingest(self) -> IngestionResult:
        """Return normalized observations without applying cleaning rules."""
        ...

