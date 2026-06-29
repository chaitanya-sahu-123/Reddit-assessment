# Hybrid GraphRAG for Time-Series Reddit Intelligence

This repository implements a production-style baseline for the Jupiter Meta Labs assignment:

- Reddit ingestion across 3 time windows
- Temporal knowledge graph extraction and persistence
- Parallel vector indexing of the same Reddit content
- Hybrid retrieval (graph + vector) with Reciprocal Rank Fusion
- Temporal query parsing (quarters, last quarter, past N months)
- LLM-powered answer generation with fallback mode

## Architecture

1. Ingestion layer
- Official Reddit API via PRAW.
- Fetches posts + nested comments with pagination/retries.
- Preserves temporal metadata and thread structure.

2. Enrichment layer
- LLM-based extraction for topics, entities, sentiment, summary.
- Heuristic fallback when API key is unavailable.

3. Temporal graph layer
- Builds a time-aware MultiDiGraph artifact per window.
- Nodes: post, comment, author, subreddit, topic, entity.
- Edges: AUTHORED, POSTED_IN, COMMENT_ON, REPLIED_TO, DISCUSSES, MENTIONS.
- Persists graph artifacts as GraphML.

4. Vector layer
- Chunks post/comment text and embeds with deterministic hashing vectors.
- Stores chunk vectors with metadata filters (time, subreddit, author, topic).
- Persists to a local JSON index.

5. Retrieval layer
- Query routing (vector-dominant, graph-dominant, hybrid, temporal).
- Temporal parser for relative and quarter-based expressions.
- Graph and vector retrieval run in parallel conceptually and are fused with RRF.

6. Answer generation
- LLM answer synthesis with citations when API key exists.
- Deterministic fallback summary with source links when unavailable.

## Repository Layout

```text
.
|- ingest.py
|- demo.py
|- .env.example
|- requirements.txt
`- src/graphrag_reddit/
   |- config.py
   |- ingestion/
   |- enrichment/
   |- graph/
   |- vector/
   |- retrieval/
   |- temporal/
   |- generation/
   |- storage/
   `- pipeline/
```

## Setup (under 10 minutes)

1. Create virtual environment (Python 3.10+).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment:

```bash
copy .env.example .env
```

4. Fill Reddit API keys and optional OpenAI key in `.env`.
5. Set PYTHONPATH and run ingestion:

```bash
set PYTHONPATH=src
python ingest.py
```

6. Run full demo:

```bash
set PYTHONPATH=src
python demo.py
```

## Demo Coverage

`demo.py` executes 4 required question classes:

1. Semantic (vector-dominant)
2. Relationship/traversal (graph-dominant)
3. Hybrid (needs both)
4. Time-series comparison (Q1 2026 vs Q4 2025)

For each query, the script prints:

- Graph-only results
- Vector-only results
- Fused results
- Generated answer with citations

## Configuration

See `.env.example` for all required keys:

- Reddit auth: `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`
- Scope: `REDDIT_SUBREDDITS`, `REDDIT_QUERY`
- Time windows: `WINDOW_1_START/END`, `WINDOW_2_START/END`, `WINDOW_3_START/END`
- Limits: `POST_LIMIT_PER_WINDOW`, `COMMENT_LIMIT_PER_POST`
- Storage: `RAW_DATA_DIR`, `GRAPH_DATA_DIR`, `VECTOR_DATA_DIR`
- Optional LLM: `OPENAI_API_KEY`, `OPENAI_MODEL`

## Tech Stack Choices and Reasoning

1. Python + PRAW
- Fastest path for official Reddit API integration with robust community support.

2. NetworkX + GraphML artifacts
- Useful for assignment-scale temporal graph traversal and inspection without external DB setup.
- Easy migration path later to Neo4j or Memgraph when scaling.

3. Local vector JSON index with deterministic embedding
- Runs without paid dependencies and supports metadata filtering immediately.
- Embedding component can be swapped with OpenAI/Gemini/local transformer models later.

4. Optional OpenAI usage
- Used during enrichment, query routing, and answer generation when key is available.
- Heuristic fallback ensures reproducible offline execution.

## Notes

- No large raw dumps are committed; generated artifacts live under local `data/`.
- Current baseline is intentionally modular so replacing graph/vector backends is straightforward.
