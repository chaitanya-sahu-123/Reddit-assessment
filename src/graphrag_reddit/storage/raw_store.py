from __future__ import annotations

from pathlib import Path

import orjson

from graphrag_reddit.models.reddit_models import IngestionBatch


class RawBatchStore:
    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def save_batch(self, batch: IngestionBatch) -> Path:
        output_path = self._base_dir / f"{batch.window_name}.json"
        payload = batch.model_dump(mode="json")
        output_path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
        return output_path
