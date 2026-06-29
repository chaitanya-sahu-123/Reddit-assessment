from __future__ import annotations

import logging

from graphrag_reddit.config import load_settings
from graphrag_reddit.pipeline.ingest_pipeline import IngestionPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


def main() -> None:
    settings = load_settings()
    pipeline = IngestionPipeline(settings)
    paths = pipeline.run()
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
