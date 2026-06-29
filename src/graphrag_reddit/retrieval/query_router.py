from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any

from graphrag_reddit.config import Settings

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    VECTOR_DOMINANT = "vector_dominant"
    GRAPH_DOMINANT = "graph_dominant"
    HYBRID = "hybrid"
    TEMPORAL_COMPARISON = "temporal_comparison"


@dataclass(frozen=True)
class QueryRoute:
    intent: QueryIntent
    graph_weight: float
    vector_weight: float


class QueryRouter:
    def __init__(self, settings: Settings) -> None:
        self._model = settings.openai_model
        self._client: Any = None
        if settings.openai_api_key:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=settings.openai_api_key)
            except Exception as exc:
                logger.warning("OpenAI unavailable for query routing, using heuristics: %s", exc)

    def route(self, query: str) -> QueryRoute:
        if self._client is not None:
            try:
                return self._route_with_llm(query)
            except Exception as exc:
                logger.warning("LLM query routing failed, using heuristics: %s", exc)
        return self._route_with_heuristics(query)

    def _route_with_llm(self, query: str) -> QueryRoute:
        assert self._client is not None
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify the query into one of: vector_dominant, graph_dominant, hybrid, temporal_comparison. "
                        "Return JSON with intent, graph_weight (0-1), vector_weight (0-1)."
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        import json

        payload = json.loads(raw)
        intent = QueryIntent(payload.get("intent", QueryIntent.HYBRID.value))
        graph_weight = float(payload.get("graph_weight", 1.0))
        vector_weight = float(payload.get("vector_weight", 1.0))
        return QueryRoute(intent=intent, graph_weight=max(graph_weight, 0.1), vector_weight=max(vector_weight, 0.1))

    @staticmethod
    def _route_with_heuristics(query: str) -> QueryRoute:
        lowered = query.lower()
        if any(token in lowered for token in ["how has", "shift", "compare", "q1", "q2", "q3", "q4", "last quarter", "past "]):
            return QueryRoute(intent=QueryIntent.TEMPORAL_COMPARISON, graph_weight=1.1, vector_weight=1.1)
        if any(token in lowered for token in ["who", "which communities", "influential", "relationship", "leading"]):
            return QueryRoute(intent=QueryIntent.GRAPH_DOMINANT, graph_weight=1.4, vector_weight=0.8)
        if any(token in lowered for token in ["what does", "explain", "overview", "sentiment around"]):
            return QueryRoute(intent=QueryIntent.VECTOR_DOMINANT, graph_weight=0.8, vector_weight=1.4)
        return QueryRoute(intent=QueryIntent.HYBRID, graph_weight=1.0, vector_weight=1.0)
