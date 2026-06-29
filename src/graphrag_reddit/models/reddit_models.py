from __future__ import annotations

from datetime import datetime, timezone
from pydantic import BaseModel, Field


class RedditComment(BaseModel):
    id: str
    parent_id: str
    post_id: str
    author: str | None
    body: str
    score: int
    created_utc: datetime
    edited_utc: datetime | None = None
    permalink: str


class RedditPost(BaseModel):
    id: str
    subreddit: str
    author: str | None
    title: str
    selftext: str
    score: int
    created_utc: datetime
    edited_utc: datetime | None = None
    num_comments: int
    permalink: str
    url: str
    comments: list[RedditComment] = Field(default_factory=list)


class IngestionBatch(BaseModel):
    window_name: str
    query: str
    subreddits: list[str]
    collected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    posts: list[RedditPost] = Field(default_factory=list)
