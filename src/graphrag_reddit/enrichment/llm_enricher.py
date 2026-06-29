from __future__ import annotations

import json
import logging
import re
from typing import Any

from graphrag_reddit.config import Settings
from graphrag_reddit.enrichment.models import ContentEnrichment, EntityMention, SentimentLabel

logger = logging.getLogger(__name__)


class LLMEnricher:
    """Extracts topics, entities and sentiment from Reddit text.

    If OPENAI_API_KEY is configured, this uses an LLM call.
    Otherwise, it falls back to deterministic heuristics so ingestion always runs.
    """

    _SYSTEM_PROMPT = (
        "You extract structured intelligence from Reddit text. "
        "Return strict JSON with keys: topics (string[]), entities ({name, kind, confidence}[]), "
        "sentiment_label (positive|neutral|negative), sentiment_score (-1..1), summary (string)."
    )

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._api_key = settings.openai_api_key
        self._model = settings.openai_model
        self._client: Any = None

        if self._api_key:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self._api_key)
            except Exception as exc:
                logger.warning("OpenAI client unavailable, falling back to heuristics: %s", exc)
                self._client = None

    def enrich_text(self, text: str) -> ContentEnrichment:
        normalized = text.strip()
        if not normalized:
            return ContentEnrichment()

        if self._client is not None:
            try:
                return self._enrich_with_openai(normalized)
            except Exception as exc:
                logger.warning("LLM enrichment failed, using heuristics: %s", exc)

        return self._enrich_with_heuristics(normalized)

    def _enrich_with_openai(self, text: str) -> ContentEnrichment:
        assert self._client is not None

        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Analyze this Reddit content and return JSON only.\n\n"
                        f"TEXT:\n{text[:7000]}"
                    ),
                },
            ],
        )

        content = response.choices[0].message.content or "{}"
        payload = json.loads(content)
        return ContentEnrichment.model_validate(payload)

    def _enrich_with_heuristics(self, text: str) -> ContentEnrichment:
        lowered = text.lower()
        positive_words = {"good", "great", "improve", "better", "love", "useful", "helpful"}
        negative_words = {"bad", "worse", "hate", "risk", "concern", "unsafe", "broken", "issue"}

        pos_count = sum(1 for token in positive_words if token in lowered)
        neg_count = sum(1 for token in negative_words if token in lowered)
        total = max(pos_count + neg_count, 1)
        score = (pos_count - neg_count) / total

        if score > 0.2:
            label = SentimentLabel.POSITIVE
        elif score < -0.2:
            label = SentimentLabel.NEGATIVE
        else:
            label = SentimentLabel.NEUTRAL

        candidates = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", text)
        freq: dict[str, int] = {}
        for token in candidates:
            key = token.lower()
            if key in {"the", "and", "for", "with", "that", "this", "from", "have", "they", "you"}:
                continue
            freq[key] = freq.get(key, 0) + 1

        sorted_tokens = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
        topics = [name for name, _count in sorted_tokens[:5]]
        entities = [EntityMention(name=name, kind="keyword", confidence=0.5) for name in topics[:8]]

        summary = " ".join(text.split())[:220]
        return ContentEnrichment(
            topics=topics,
            entities=entities,
            sentiment_label=label,
            sentiment_score=max(min(score, 1.0), -1.0),
            summary=summary,
        )
