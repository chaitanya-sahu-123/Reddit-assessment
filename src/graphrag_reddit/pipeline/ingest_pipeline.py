from __future__ import annotations

import logging

from graphrag_reddit.config import Settings
from graphrag_reddit.enrichment.llm_enricher import LLMEnricher
from graphrag_reddit.enrichment.models import ContentEnrichment
from graphrag_reddit.graph.temporal_graph_store import TemporalGraphStore
from graphrag_reddit.ingestion.reddit_client import RedditIngestionClient
from graphrag_reddit.models.reddit_models import IngestionBatch
from graphrag_reddit.storage.raw_store import RawBatchStore
from graphrag_reddit.vector.local_index import LocalVectorIndex

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._reddit_client = RedditIngestionClient(settings)
        self._store = RawBatchStore(settings.raw_data_dir)
        self._enricher = LLMEnricher(settings)
        self._graph_store = TemporalGraphStore(settings.graph_data_dir)
        self._vector_index = LocalVectorIndex(settings.vector_data_dir / "index.json")

    def run(self) -> list[str]:
        saved_paths: list[str] = []
        for window in self._settings.windows:
            logger.info("Collecting reddit data for %s (%s to %s)", window.name, window.start, window.end)
            posts = self._reddit_client.fetch_posts_for_window(
                window,
                query=self._settings.query,
                subreddits=self._settings.subreddits,
                post_limit=self._settings.post_limit_per_window,
                comment_limit=self._settings.comment_limit_per_post,
            )

            batch = IngestionBatch(
                window_name=window.name,
                query=self._settings.query,
                subreddits=self._settings.subreddits,
                posts=posts,
            )
            path = self._store.save_batch(batch)
            logger.info("Saved %d posts for %s to %s", len(posts), window.name, path)
            saved_paths.append(str(path))

            post_enrichment: dict[str, ContentEnrichment] = {}
            comment_enrichment: dict[str, ContentEnrichment] = {}
            for post in batch.posts:
                post_text = f"{post.title}\n\n{post.selftext}".strip()
                post_enrichment[post.id] = self._enricher.enrich_text(post_text)
                for comment in post.comments:
                    comment_enrichment[comment.id] = self._enricher.enrich_text(comment.body)

            graph_path, graph_summary = self._graph_store.build_and_save(
                batch,
                post_enrichment=post_enrichment,
                comment_enrichment=comment_enrichment,
            )
            logger.info("Saved graph artifacts for %s to %s and %s", window.name, graph_path, graph_summary)
            saved_paths.append(str(graph_path))
            saved_paths.append(str(graph_summary))

            self._vector_index.add_batch(
                batch,
                post_enrichment=post_enrichment,
                comment_enrichment=comment_enrichment,
            )

        vector_path = self._vector_index.save()
        logger.info("Saved vector index to %s", vector_path)
        saved_paths.append(str(vector_path))

        return saved_paths
