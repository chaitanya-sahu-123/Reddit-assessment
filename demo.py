from __future__ import annotations

import logging

from graphrag_reddit.config import load_settings
from graphrag_reddit.generation.answer_generator import AnswerGenerator
from graphrag_reddit.pipeline.ingest_pipeline import IngestionPipeline
from graphrag_reddit.retrieval.hybrid_retriever import HybridRetriever


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


def _print_hits(title: str, hits, limit: int = 5) -> None:
    print(f"\n{title}")
    if not hits:
        print("  - no hits")
        return

    for idx, hit in enumerate(hits[:limit], start=1):
        text = " ".join(hit.text.split())[:180]
        created = hit.created_utc or "n/a"
        citation = hit.permalink or "citation unavailable"
        print(f"  {idx}. score={hit.score:.4f} | time={created}")
        print(f"     {text}")
        print(f"     source: {citation}")


def _ensure_artifacts(settings) -> None:
    has_graph = any(settings.graph_data_dir.glob("*.graphml"))
    has_vector = (settings.vector_data_dir / "index.json").exists()
    if has_graph and has_vector:
        return

    print("No complete graph/vector artifacts found. Running ingestion pipeline first...")
    pipeline = IngestionPipeline(settings)
    pipeline.run()


def main() -> None:
    settings = load_settings()
    _ensure_artifacts(settings)

    retriever = HybridRetriever(settings)
    answer_generator = AnswerGenerator(settings)

    queries = [
        ("semantic", "What are the most discussed pain points in RAG system deployment?"),
        ("graph", "Which communities are leading the conversation on open-source LLMs, and who are the influential voices?"),
        ("hybrid", "How do concerns about AI safety relate to open-source model adoption patterns?"),
        ("time_series", "What emerging concerns about AI safety appeared in Q1 2026 that were not discussed in Q4 2025?"),
    ]

    for query_type, query in queries:
        print("\n" + "=" * 100)
        print(f"QUERY TYPE: {query_type}")
        print(f"QUERY: {query}")

        result = retriever.search(query, top_k=6)
        _print_hits("Graph-only results", result.graph_hits)
        _print_hits("Vector-only results", result.vector_hits)
        _print_hits("Fused results", result.fused_hits)

        if result.temporal.comparison is not None:
            _print_hits("Graph comparison-period results", result.graph_comparison_hits)
            _print_hits("Vector comparison-period results", result.vector_comparison_hits)

        answer = answer_generator.generate(result)
        print("\nGenerated answer")
        print(answer)


if __name__ == "__main__":
    main()
