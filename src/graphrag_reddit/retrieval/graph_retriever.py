from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import networkx as nx

from graphrag_reddit.retrieval.models import QueryFilters, RetrievalHit


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b", text)}


class TemporalGraphRetriever:
    def __init__(self, graph_dir: Path) -> None:
        self._graph_dir = graph_dir
        self._graphs: list[tuple[str, nx.MultiDiGraph]] = []
        self._loaded = False

    def load(self) -> None:
        self._graphs = []
        for path in sorted(self._graph_dir.glob("*.graphml")):
            graph = nx.read_graphml(path)
            self._graphs.append((path.stem, graph))
        self._loaded = True

    @staticmethod
    def _node_text(data: dict[str, str]) -> str:
        parts = [
            data.get("title", ""),
            data.get("body", ""),
            data.get("summary", ""),
            data.get("name", ""),
            data.get("author", ""),
            data.get("subreddit", ""),
        ]
        return " ".join(part for part in parts if part)

    @staticmethod
    def _extract_date(raw: str | None) -> datetime | None:
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return None

    @staticmethod
    def _match_filters(data: dict[str, str], filters: QueryFilters) -> bool:
        created = TemporalGraphRetriever._extract_date(data.get("created_utc"))
        created_date = created.date() if created else None
        if filters.start_date and created_date and created_date < filters.start_date:
            return False
        if filters.end_date and created_date and created_date > filters.end_date:
            return False

        if filters.subreddits:
            subreddit = data.get("subreddit", "").lower()
            if subreddit and subreddit not in {s.lower() for s in filters.subreddits}:
                return False

        if filters.authors:
            author = data.get("author", "").lower()
            if author and author not in {a.lower() for a in filters.authors}:
                return False

        if filters.topics:
            text = TemporalGraphRetriever._node_text(data).lower()
            if not any(topic.lower() in text for topic in filters.topics):
                return False

        return True

    @staticmethod
    def _citation_for_node(graph: nx.MultiDiGraph, node_id: str, data: dict[str, str]) -> str:
        permalink = data.get("permalink", "")
        if permalink:
            return permalink

        for neighbor in graph.successors(node_id):
            neighbor_permalink = graph.nodes[neighbor].get("permalink", "")
            if neighbor_permalink:
                return str(neighbor_permalink)
        return ""

    def search(self, query: str, filters: QueryFilters, top_k: int = 10) -> list[RetrievalHit]:
        if not self._loaded:
            self.load()

        keywords = _tokenize(query)
        if not keywords:
            return []

        ranked: list[RetrievalHit] = []
        for window_name, graph in self._graphs:
            for node_id, raw_data in graph.nodes(data=True):
                data = {str(k): str(v) for k, v in raw_data.items()}
                if not self._match_filters(data, filters):
                    continue

                text = self._node_text(data)
                node_tokens = _tokenize(text)
                if not node_tokens:
                    continue

                overlap = len(keywords.intersection(node_tokens))
                if overlap == 0:
                    continue

                degree_bonus = min(graph.degree(node_id) / 10.0, 2.0)
                score = float(overlap) + degree_bonus

                neighbors = []
                for neighbor in graph.successors(node_id):
                    neighbor_data = graph.nodes[neighbor]
                    neighbor_text = self._node_text({str(k): str(v) for k, v in neighbor_data.items()}).strip()
                    if neighbor_text:
                        neighbors.append(neighbor_text[:140])
                    if len(neighbors) >= 2:
                        break

                context = text.strip()
                if neighbors:
                    context = f"{context} | Connected: {' ; '.join(neighbors)}"

                ranked.append(
                    RetrievalHit(
                        source="graph",
                        item_id=str(node_id),
                        score=score,
                        text=context[:900],
                        permalink=self._citation_for_node(graph, str(node_id), data),
                        created_utc=data.get("created_utc"),
                        metadata={
                            "window_name": window_name,
                            "type": data.get("type", "unknown"),
                            "author": data.get("author", ""),
                            "subreddit": data.get("subreddit", ""),
                        },
                    )
                )

        ranked.sort(key=lambda hit: hit.score, reverse=True)
        return ranked[:top_k]
