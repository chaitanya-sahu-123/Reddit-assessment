from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re

import orjson

from graphrag_reddit.enrichment.models import ContentEnrichment
from graphrag_reddit.models.reddit_models import IngestionBatch
from graphrag_reddit.retrieval.models import QueryFilters, RetrievalHit


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b", text.lower())


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(v * v for v in left))
    right_norm = math.sqrt(sum(v * v for v in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class HashingEmbedder:
    """Simple deterministic embedding to keep the pipeline runnable without extra infra."""

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for token in _tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % self._dimensions
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector


@dataclass
class VectorChunk:
    chunk_id: str
    text: str
    vector: list[float]
    metadata: dict[str, str]


class LocalVectorIndex:
    def __init__(self, index_path: Path) -> None:
        self._index_path = index_path
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = HashingEmbedder()
        self._chunks: list[VectorChunk] = []

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
        normalized = " ".join(text.split())
        if not normalized:
            return []
        if len(normalized) <= chunk_size:
            return [normalized]

        chunks: list[str] = []
        start = 0
        while start < len(normalized):
            end = min(start + chunk_size, len(normalized))
            chunks.append(normalized[start:end])
            if end >= len(normalized):
                break
            start = max(end - overlap, start + 1)
        return chunks

    @staticmethod
    def _derive_topics(text: str, enrichment: ContentEnrichment | None) -> str:
        if enrichment and enrichment.topics:
            return ",".join(enrichment.topics[:8])

        freq: dict[str, int] = {}
        for token in _tokenize(text):
            if token in {"the", "and", "for", "with", "that", "this", "from", "have", "they", "you"}:
                continue
            freq[token] = freq.get(token, 0) + 1

        return ",".join(name for name, _count in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:6])

    def add_batch(
        self,
        batch: IngestionBatch,
        post_enrichment: dict[str, ContentEnrichment] | None = None,
        comment_enrichment: dict[str, ContentEnrichment] | None = None,
    ) -> None:
        post_enrichment = post_enrichment or {}
        comment_enrichment = comment_enrichment or {}

        for post in batch.posts:
            base_text = f"{post.title}\n\n{post.selftext}".strip()
            post_topics = self._derive_topics(base_text, post_enrichment.get(post.id))
            for index, chunk in enumerate(self._chunk_text(base_text)):
                chunk_id = f"post:{post.id}:{index}"
                self._chunks.append(
                    VectorChunk(
                        chunk_id=chunk_id,
                        text=chunk,
                        vector=self._embedder.embed(chunk),
                        metadata={
                            "window_name": batch.window_name,
                            "kind": "post",
                            "content_id": post.id,
                            "subreddit": post.subreddit,
                            "author": post.author or "[deleted]",
                            "created_utc": post.created_utc.isoformat(),
                            "permalink": post.permalink,
                            "topics": post_topics,
                        },
                    )
                )

            for comment in post.comments:
                comment_topics = self._derive_topics(comment.body, comment_enrichment.get(comment.id))
                for index, chunk in enumerate(self._chunk_text(comment.body)):
                    chunk_id = f"comment:{comment.id}:{index}"
                    self._chunks.append(
                        VectorChunk(
                            chunk_id=chunk_id,
                            text=chunk,
                            vector=self._embedder.embed(chunk),
                            metadata={
                                "window_name": batch.window_name,
                                "kind": "comment",
                                "content_id": comment.id,
                                "post_id": comment.post_id,
                                "subreddit": post.subreddit,
                                "author": comment.author or "[deleted]",
                                "created_utc": comment.created_utc.isoformat(),
                                "permalink": comment.permalink,
                                "topics": comment_topics,
                            },
                        )
                    )

    def save(self) -> Path:
        payload = {
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "vector": chunk.vector,
                    "metadata": chunk.metadata,
                }
                for chunk in self._chunks
            ]
        }
        self._index_path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
        return self._index_path

    def load(self) -> None:
        if not self._index_path.exists():
            self._chunks = []
            return

        payload = orjson.loads(self._index_path.read_bytes())
        self._chunks = [
            VectorChunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                vector=[float(v) for v in item["vector"]],
                metadata={str(k): str(v) for k, v in item["metadata"].items()},
            )
            for item in payload.get("chunks", [])
        ]

    @staticmethod
    def _matches_filters(chunk: VectorChunk, filters: QueryFilters) -> bool:
        metadata = chunk.metadata

        created_raw = metadata.get("created_utc")
        created_date = None
        if created_raw:
            try:
                created_date = datetime.fromisoformat(created_raw).date()
            except ValueError:
                created_date = None

        if filters.start_date and created_date and created_date < filters.start_date:
            return False
        if filters.end_date and created_date and created_date > filters.end_date:
            return False

        if filters.subreddits:
            subreddit = metadata.get("subreddit", "").lower()
            if subreddit not in {s.lower() for s in filters.subreddits}:
                return False

        if filters.authors:
            author = metadata.get("author", "").lower()
            if author not in {a.lower() for a in filters.authors}:
                return False

        if filters.topics:
            topic_text = metadata.get("topics", "").lower()
            if not any(topic.lower() in topic_text for topic in filters.topics):
                return False

        return True

    def search(self, query: str, filters: QueryFilters, top_k: int = 10) -> list[RetrievalHit]:
        if not self._chunks:
            self.load()
        if not self._chunks:
            return []

        query_vector = self._embedder.embed(query)
        ranked: list[RetrievalHit] = []
        for chunk in self._chunks:
            if not self._matches_filters(chunk, filters):
                continue

            score = _cosine_similarity(query_vector, chunk.vector)
            if score <= 0:
                continue

            ranked.append(
                RetrievalHit(
                    source="vector",
                    item_id=chunk.chunk_id,
                    score=score,
                    text=chunk.text,
                    permalink=chunk.metadata.get("permalink", ""),
                    created_utc=chunk.metadata.get("created_utc"),
                    metadata=chunk.metadata,
                )
            )

        ranked.sort(key=lambda hit: hit.score, reverse=True)
        return ranked[:top_k]
