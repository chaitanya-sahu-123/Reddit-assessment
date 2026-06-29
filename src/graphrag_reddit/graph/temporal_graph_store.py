from __future__ import annotations

from pathlib import Path

import networkx as nx
import orjson

from graphrag_reddit.enrichment.models import ContentEnrichment
from graphrag_reddit.models.reddit_models import IngestionBatch, RedditComment, RedditPost


class TemporalGraphStore:
    """Builds and persists a time-aware graph artifact from an ingestion batch."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _post_node_id(post_id: str) -> str:
        return f"post:{post_id}"

    @staticmethod
    def _comment_node_id(comment_id: str) -> str:
        return f"comment:{comment_id}"

    @staticmethod
    def _author_node_id(author: str) -> str:
        return f"author:{author.lower()}"

    @staticmethod
    def _subreddit_node_id(subreddit: str) -> str:
        return f"subreddit:{subreddit.lower()}"

    @staticmethod
    def _topic_node_id(topic: str) -> str:
        return f"topic:{topic.lower()}"

    @staticmethod
    def _entity_node_id(entity: str) -> str:
        return f"entity:{entity.lower()}"

    def build_and_save(
        self,
        batch: IngestionBatch,
        post_enrichment: dict[str, ContentEnrichment],
        comment_enrichment: dict[str, ContentEnrichment],
    ) -> tuple[Path, Path]:
        graph = nx.MultiDiGraph()

        for post in batch.posts:
            self._add_post(graph, post, post_enrichment.get(post.id, ContentEnrichment()))
            for comment in post.comments:
                self._add_comment(graph, post, comment, comment_enrichment.get(comment.id, ContentEnrichment()))

        graph_path = self._base_dir / f"{batch.window_name}.graphml"
        nx.write_graphml(graph, graph_path)

        metadata_path = self._base_dir / f"{batch.window_name}.summary.json"
        metadata = {
            "window_name": batch.window_name,
            "query": batch.query,
            "subreddits": batch.subreddits,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
        }
        metadata_path.write_bytes(orjson.dumps(metadata, option=orjson.OPT_INDENT_2))

        return graph_path, metadata_path

    def _add_post(self, graph: nx.MultiDiGraph, post: RedditPost, enrichment: ContentEnrichment) -> None:
        post_node = self._post_node_id(post.id)
        created = post.created_utc.isoformat()

        graph.add_node(
            post_node,
            type="post",
            post_id=post.id,
            title=post.title,
            subreddit=post.subreddit,
            author=post.author or "[deleted]",
            created_utc=created,
            sentiment_label=enrichment.sentiment_label.value,
            sentiment_score=str(enrichment.sentiment_score),
            summary=enrichment.summary,
            permalink=post.permalink,
        )

        subreddit_node = self._subreddit_node_id(post.subreddit)
        graph.add_node(subreddit_node, type="subreddit", name=post.subreddit)
        graph.add_edge(post_node, subreddit_node, type="POSTED_IN", created_utc=created)

        if post.author:
            author_node = self._author_node_id(post.author)
            graph.add_node(author_node, type="author", name=post.author)
            graph.add_edge(author_node, post_node, type="AUTHORED", created_utc=created)

        self._attach_enrichment(graph, post_node, enrichment, created)

    def _add_comment(
        self,
        graph: nx.MultiDiGraph,
        post: RedditPost,
        comment: RedditComment,
        enrichment: ContentEnrichment,
    ) -> None:
        comment_node = self._comment_node_id(comment.id)
        created = comment.created_utc.isoformat()

        graph.add_node(
            comment_node,
            type="comment",
            comment_id=comment.id,
            post_id=comment.post_id,
            author=comment.author or "[deleted]",
            body=comment.body[:1200],
            created_utc=created,
            sentiment_label=enrichment.sentiment_label.value,
            sentiment_score=str(enrichment.sentiment_score),
            summary=enrichment.summary,
            permalink=comment.permalink,
        )

        post_node = self._post_node_id(post.id)
        graph.add_edge(comment_node, post_node, type="COMMENT_ON", created_utc=created)

        if comment.author:
            author_node = self._author_node_id(comment.author)
            graph.add_node(author_node, type="author", name=comment.author)
            graph.add_edge(author_node, comment_node, type="AUTHORED", created_utc=created)

        parent_is_comment = comment.parent_id.startswith("t1_")
        if parent_is_comment:
            parent_comment_id = comment.parent_id.replace("t1_", "", 1)
            graph.add_edge(comment_node, self._comment_node_id(parent_comment_id), type="REPLIED_TO", created_utc=created)
        else:
            parent_post_id = comment.parent_id.replace("t3_", "", 1)
            graph.add_edge(comment_node, self._post_node_id(parent_post_id), type="REPLIED_TO", created_utc=created)

        self._attach_enrichment(graph, comment_node, enrichment, created)

    def _attach_enrichment(
        self,
        graph: nx.MultiDiGraph,
        source_node: str,
        enrichment: ContentEnrichment,
        created_utc: str,
    ) -> None:
        for topic in enrichment.topics:
            topic_node = self._topic_node_id(topic)
            graph.add_node(topic_node, type="topic", name=topic)
            graph.add_edge(source_node, topic_node, type="DISCUSSES", created_utc=created_utc)

        for entity in enrichment.entities:
            entity_node = self._entity_node_id(entity.name)
            graph.add_node(entity_node, type="entity", name=entity.name, kind=entity.kind)
            graph.add_edge(
                source_node,
                entity_node,
                type="MENTIONS",
                created_utc=created_utc,
                confidence=str(entity.confidence),
            )
