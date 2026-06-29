from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

import praw
from praw.models import MoreComments
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from graphrag_reddit.config import Settings, TimeWindow
from graphrag_reddit.models.reddit_models import RedditComment, RedditPost


class RedditIngestionClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._reddit = praw.Reddit(
            client_id=settings.reddit_client_id,
            client_secret=settings.reddit_client_secret,
            user_agent=settings.reddit_user_agent,
            check_for_async=False,
        )

    @staticmethod
    def _as_datetime(ts: float | None) -> datetime | None:
        if ts is None:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_submission_comments(self, submission: praw.models.Submission, limit: int) -> list[RedditComment]:
        submission.comments.replace_more(limit=0)
        comments: list[RedditComment] = []

        for comment in submission.comments.list():
            if isinstance(comment, MoreComments):
                continue
            if len(comments) >= limit:
                break

            comments.append(
                RedditComment(
                    id=comment.id,
                    parent_id=comment.parent_id,
                    post_id=submission.id,
                    author=str(comment.author) if comment.author else None,
                    body=comment.body or "",
                    score=int(comment.score or 0),
                    created_utc=self._as_datetime(comment.created_utc) or datetime.now(timezone.utc),
                    edited_utc=self._as_datetime(comment.edited if isinstance(comment.edited, (float, int)) else None),
                    permalink=f"https://reddit.com{comment.permalink}",
                )
            )

        return comments

    def _iter_submissions(self, subreddits: Iterable[str], query: str, limit: int):
        subreddit_expr = "+".join(subreddits)
        subreddit = self._reddit.subreddit(subreddit_expr)
        return subreddit.search(query=query, sort="new", syntax="lucene", limit=limit)

    def fetch_posts_for_window(self, window: TimeWindow, *, query: str, subreddits: list[str], post_limit: int, comment_limit: int) -> list[RedditPost]:
        posts: list[RedditPost] = []

        for submission in self._iter_submissions(subreddits, query, post_limit * 3):
            created = self._as_datetime(submission.created_utc)
            if created is None:
                continue

            created_date = created.date()
            if created_date < window.start or created_date > window.end:
                continue

            post = RedditPost(
                id=submission.id,
                subreddit=str(submission.subreddit.display_name),
                author=str(submission.author) if submission.author else None,
                title=submission.title or "",
                selftext=submission.selftext or "",
                score=int(submission.score or 0),
                created_utc=created,
                edited_utc=self._as_datetime(submission.edited if isinstance(submission.edited, (float, int)) else None),
                num_comments=int(submission.num_comments or 0),
                permalink=f"https://reddit.com{submission.permalink}",
                url=submission.url or "",
                comments=self._fetch_submission_comments(submission, comment_limit),
            )
            posts.append(post)
            if len(posts) >= post_limit:
                break

        return posts
