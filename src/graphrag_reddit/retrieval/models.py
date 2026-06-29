from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class QueryFilters:
    start_date: date | None = None
    end_date: date | None = None
    subreddits: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)


@dataclass
class RetrievalHit:
    source: str
    item_id: str
    score: float
    text: str
    permalink: str
    created_utc: str | None
    metadata: dict[str, str]
