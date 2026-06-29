from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class TimeWindow:
    name: str
    start: date
    end: date


@dataclass(frozen=True)
class Settings:
    reddit_client_id: str
    reddit_client_secret: str
    reddit_user_agent: str
    subreddits: list[str]
    query: str
    windows: list[TimeWindow]
    post_limit_per_window: int
    comment_limit_per_post: int
    raw_data_dir: Path
    graph_data_dir: Path
    vector_data_dir: Path
    openai_api_key: str | None
    openai_model: str



def _required(key: str) -> str:
    value = os.getenv(key, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {key}")
    return value



def _parse_window(name: str, start_key: str, end_key: str) -> TimeWindow:
    start = date.fromisoformat(_required(start_key))
    end = date.fromisoformat(_required(end_key))
    if end < start:
        raise ValueError(f"Invalid window {name}: end date before start date")
    return TimeWindow(name=name, start=start, end=end)



def load_settings() -> Settings:
    load_dotenv()

    subreddits = [s.strip() for s in _required("REDDIT_SUBREDDITS").split(",") if s.strip()]
    windows = [
        _parse_window("window_1", "WINDOW_1_START", "WINDOW_1_END"),
        _parse_window("window_2", "WINDOW_2_START", "WINDOW_2_END"),
        _parse_window("window_3", "WINDOW_3_START", "WINDOW_3_END"),
    ]

    raw_data_dir = Path(os.getenv("RAW_DATA_DIR", "data/raw")).resolve()
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    graph_data_dir = Path(os.getenv("GRAPH_DATA_DIR", "data/graph")).resolve()
    graph_data_dir.mkdir(parents=True, exist_ok=True)
    vector_data_dir = Path(os.getenv("VECTOR_DATA_DIR", "data/vector")).resolve()
    vector_data_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        reddit_client_id=_required("REDDIT_CLIENT_ID"),
        reddit_client_secret=_required("REDDIT_CLIENT_SECRET"),
        reddit_user_agent=_required("REDDIT_USER_AGENT"),
        subreddits=subreddits,
        query=os.getenv("REDDIT_QUERY", "llm|rag").strip() or "llm|rag",
        windows=windows,
        post_limit_per_window=int(os.getenv("POST_LIMIT_PER_WINDOW", "200")),
        comment_limit_per_post=int(os.getenv("COMMENT_LIMIT_PER_POST", "50")),
        raw_data_dir=raw_data_dir,
        graph_data_dir=graph_data_dir,
        vector_data_dir=vector_data_dir,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip() or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
    )
