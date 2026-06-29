from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class EntityMention(BaseModel):
    name: str
    kind: str = "concept"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ContentEnrichment(BaseModel):
    topics: list[str] = Field(default_factory=list)
    entities: list[EntityMention] = Field(default_factory=list)
    sentiment_label: SentimentLabel = SentimentLabel.NEUTRAL
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    summary: str = ""
