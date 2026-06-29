from __future__ import annotations

import logging
from typing import Any

from graphrag_reddit.config import Settings
from graphrag_reddit.retrieval.hybrid_retriever import HybridRetrievalResult

logger = logging.getLogger(__name__)


class AnswerGenerator:
    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.openai_api_key
        self._model = settings.openai_model
        self._client: Any = None
        if self._api_key:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self._api_key)
            except Exception as exc:
                logger.warning("OpenAI client unavailable for answer generation: %s", exc)
                self._client = None

    def generate(self, result: HybridRetrievalResult) -> str:
        if self._client is not None:
            try:
                return self._generate_with_llm(result)
            except Exception as exc:
                logger.warning("LLM answer generation failed, using fallback: %s", exc)
        return self._generate_fallback(result)

    def _generate_with_llm(self, result: HybridRetrievalResult) -> str:
        assert self._client is not None

        context_blocks = []
        for hit in result.fused_hits[:8]:
            context_blocks.append(
                "\n".join(
                    [
                        f"SOURCE={hit.source}",
                        f"ITEM_ID={hit.item_id}",
                        f"TIME={hit.created_utc or 'unknown'}",
                        f"PERMALINK={hit.permalink}",
                        f"TEXT={hit.text[:700]}",
                    ]
                )
            )

        temporal_line = "No explicit comparison period"
        if result.temporal.comparison is not None:
            temporal_line = (
                f"Comparison period: {result.temporal.comparison.start_date} to {result.temporal.comparison.end_date}"
            )

        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer analytical Reddit intelligence questions. "
                        "Cite evidence with markdown links using permalink URLs. "
                        "If query compares periods, provide side-by-side analysis."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Query: {result.query}\n"
                        f"Primary period: {result.temporal.primary.start_date} to {result.temporal.primary.end_date}\n"
                        f"{temporal_line}\n\n"
                        "Context:\n"
                        + "\n\n".join(context_blocks)
                    ),
                },
            ],
        )

        return response.choices[0].message.content or "No answer generated."

    def _generate_fallback(self, result: HybridRetrievalResult) -> str:
        if not result.fused_hits:
            return "No supporting evidence was retrieved for this query."

        lines = ["Answer summary based on fused graph + vector retrieval:"]
        for index, hit in enumerate(result.fused_hits[:5], start=1):
            citation = hit.permalink or "citation unavailable"
            lines.append(f"{index}. {hit.text[:180]} (source: {citation})")

        if result.temporal.comparison is not None:
            lines.append("")
            lines.append("Comparison period highlights:")
            compare_pool = result.graph_comparison_hits[:2] + result.vector_comparison_hits[:2]
            if compare_pool:
                for index, hit in enumerate(compare_pool[:4], start=1):
                    citation = hit.permalink or "citation unavailable"
                    lines.append(f"{index}. {hit.text[:160]} (source: {citation})")
            else:
                lines.append("No evidence found for the comparison period.")

        return "\n".join(lines)
