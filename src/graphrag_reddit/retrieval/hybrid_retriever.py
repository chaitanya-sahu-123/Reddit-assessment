from __future__ import annotations

from dataclasses import dataclass

from graphrag_reddit.config import Settings
from graphrag_reddit.retrieval.graph_retriever import TemporalGraphRetriever
from graphrag_reddit.retrieval.models import QueryFilters, RetrievalHit
from graphrag_reddit.retrieval.query_router import QueryRouter
from graphrag_reddit.temporal.query_time_parser import ParsedTemporalQuery, parse_temporal_filters
from graphrag_reddit.vector.local_index import LocalVectorIndex


@dataclass
class HybridRetrievalResult:
    query: str
    temporal: ParsedTemporalQuery
    graph_hits: list[RetrievalHit]
    vector_hits: list[RetrievalHit]
    fused_hits: list[RetrievalHit]
    graph_comparison_hits: list[RetrievalHit]
    vector_comparison_hits: list[RetrievalHit]


def reciprocal_rank_fusion(
    graph_hits: list[RetrievalHit],
    vector_hits: list[RetrievalHit],
    top_k: int,
    k: int = 60,
) -> list[RetrievalHit]:
    score_map: dict[str, float] = {}
    exemplar: dict[str, RetrievalHit] = {}

    for rank, hit in enumerate(graph_hits, start=1):
        key = f"{hit.source}:{hit.item_id}"
        score_map[key] = score_map.get(key, 0.0) + 1.0 / (k + rank)
        exemplar[key] = hit

    for rank, hit in enumerate(vector_hits, start=1):
        key = f"{hit.source}:{hit.item_id}"
        score_map[key] = score_map.get(key, 0.0) + 1.0 / (k + rank)
        exemplar[key] = hit

    ranked_keys = sorted(score_map.keys(), key=lambda item: score_map[item], reverse=True)
    fused: list[RetrievalHit] = []
    for key in ranked_keys[:top_k]:
        base_hit = exemplar[key]
        fused.append(
            RetrievalHit(
                source="fused",
                item_id=base_hit.item_id,
                score=score_map[key],
                text=base_hit.text,
                permalink=base_hit.permalink,
                created_utc=base_hit.created_utc,
                metadata={**base_hit.metadata, "fused_from": key.split(":", 1)[0]},
            )
        )
    return fused


class HybridRetriever:
    def __init__(self, settings: Settings) -> None:
        self._graph = TemporalGraphRetriever(settings.graph_data_dir)
        self._vector = LocalVectorIndex(settings.vector_data_dir / "index.json")
        self._router = QueryRouter(settings)

    def _run_single(self, query: str, filters: QueryFilters, top_k: int) -> tuple[list[RetrievalHit], list[RetrievalHit], list[RetrievalHit]]:
        route = self._router.route(query)
        graph_k = max(int(top_k * 2 * route.graph_weight), top_k)
        vector_k = max(int(top_k * 2 * route.vector_weight), top_k)
        graph_hits = self._graph.search(query, filters, top_k=graph_k)
        vector_hits = self._vector.search(query, filters, top_k=vector_k)
        fused = reciprocal_rank_fusion(graph_hits, vector_hits, top_k=top_k)
        return graph_hits[:top_k], vector_hits[:top_k], fused

    def search(self, query: str, *, top_k: int = 8) -> HybridRetrievalResult:
        temporal = parse_temporal_filters(query)
        graph_hits, vector_hits, fused_hits = self._run_single(query, temporal.primary, top_k)

        graph_compare: list[RetrievalHit] = []
        vector_compare: list[RetrievalHit] = []
        if temporal.comparison is not None:
            graph_compare, vector_compare, _fused_compare = self._run_single(query, temporal.comparison, top_k)

        return HybridRetrievalResult(
            query=query,
            temporal=temporal,
            graph_hits=graph_hits,
            vector_hits=vector_hits,
            fused_hits=fused_hits,
            graph_comparison_hits=graph_compare,
            vector_comparison_hits=vector_compare,
        )
