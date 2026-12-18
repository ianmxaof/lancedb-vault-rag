# lancedb-vault-rag

Local hybrid retrieval over a Markdown / Obsidian vault: **LanceDB vectors + native full-text search, fused and reranked**, with a benchmark harness whose gates decide whether a change ships. CPU-only (fastembed / ONNX), no hosted services.

![lancedb-vault-rag architecture: vault, ingest, LanceDB tables, compaction, retrieval, benchmark gates](docs/diagrams/architecture.svg)

This is the retrieval core extracted from a larger private personal-knowledge app. The UI and model-serving layers stay private; everything needed to ingest a vault, search it, and benchmark it is here.

## What's in it

| Piece | File |
|---|---|
| Heading-aware chunking, frontmatter/tags metadata, Obsidian deep links | `scripts/obsidian_chunker.py`, `scripts/obsidian_metadata.py` |
| Ingester: one LanceDB write per note, replace-by-file hard delete, SHA-256 content dedup, SQLite ingestion ledger | `scripts/obsidian_rag_ingester.py`, `scripts/obsidian_ledger.py` |
| Bulk ingest with a cross-process lock (PID + start-time check, safe on Windows) | `scripts/obsidian_bulk_ingest.py` |
| Compaction + FTS index maintenance (second optimize pass so the FTS index doesn't block fragment merges) | `scripts/compact_obsidian_lancedb.py` |
| Retrieval: dense + FTS candidates → reciprocal rank fusion → duplicate-text collapse → cross-encoder rerank on 512-char passages | `src/obsidian_lance_retrieval.py` |
| Routing rule that keeps chat transcripts in their own table so they don't crowd curated notes | `scripts/rag_routing.py` |
| Benchmark with falsifiable gates (latency, keyword hits, transcript share, fragment count) and nDCG@3 against graded labels | `scripts/rag_bench.py`, `tests/test_rag_bench_gates.py` |

## How it works

![One query: dense and full-text candidates, reciprocal rank fusion, duplicate collapse, cross-encoder rerank, top-k with deep links](docs/diagrams/retrieval.svg)

Ingest writes each note once, so a table stays a handful of fragments that compaction can merge, and keeps chat transcripts in their own table under one routing rule. A query pulls candidates from the vector index and the full-text index, fuses them by rank, collapses rows with identical text, and lets a cross-encoder order the survivors on 512-character passages.

## Results

Measured on the author's private vault (personal notes, raw inbox captures and chat transcripts), same machine, before and after the tuning pass. In the original private repo each step was a separate commit gated by `rag_bench.py`.

| Gate | Baseline | After |
|---|---|---|
| Vector search, median | 950 ms | 54 ms |
| End-to-end query (embed + hybrid + rerank), median | 4,054 ms | 1,026 ms |
| Queries with keyword (FTS) hits | 0 / 8 (no index) | 8 / 8 |
| Fragments per table | 4,581 / 2,240 | 1 / 1 / 1 |
| Transcript share of top-3 results | 0.50 | 0.0 |

Rerank passage-length sweep (nDCG@3): 512 chars **0.89** at 958 ms vs. full-length passages 0.61 at 4,617 ms. Caveat: 8 queries with agent-assigned graded labels drawn from the same candidate pools, so treat it as directional, not a published benchmark.

What moved the numbers: a write path that created one fragment per chunk (fixed to one write per note, plus compaction), no FTS index (added and maintained after every ingest), heavy cross-file duplication (5,155 curated rows held 540 unique texts; content-hash dedup), transcripts mixed into curated tables (split by a single routing rule), and full-length rerank passages (truncated to 512 chars).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Put your notes in knowledge/notes/ (copy them, or symlink/junction your vault there)
mkdir -p knowledge && ln -s ~/my-vault knowledge/notes
python scripts/obsidian_bulk_ingest.py --dry-run     # list what would be ingested
python scripts/obsidian_bulk_ingest.py               # embed + write to data/lancedb (first run downloads ~300 MB of models)
python scripts/compact_obsidian_lancedb.py           # compact + refresh FTS index

python -c "from src.obsidian_lance_retrieval import retrieve_obsidian_context as r; print(r('how do I deploy', k=3))"

# Benchmark your own vault: put one query per line in a file
RAG_BENCH_QUERIES=queries.txt python scripts/rag_bench.py --out bench.json
```

`--paths sub/folder` limits ingest to vault-relative folders. Other settings are environment variables; see `scripts/config.py` (`OBSIDIAN_VAULT_PATH` / `OBSIDIAN_VAULT_NAME` only set the vault used for `obsidian://` deep links).

## Tests

```bash
pytest -q
```

Unit tests run against temporary LanceDB tables. The live benchmark gates (`tests/test_rag_bench_gates.py`) skip unless `data/lancedb` exists; run them after ingesting your own vault.

## Security

Report vulnerabilities privately, see [`SECURITY.md`](SECURITY.md).

## License

[MIT](LICENSE)
