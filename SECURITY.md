# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. Do not open a public issue for a vulnerability.

You can expect an acknowledgement within a few days. Fixes land on `main`; there are no maintained release branches.

## What is in scope

- Ingest reading or writing outside the configured vault folders (`OBSIDIAN_WATCH_DIRS`, `--paths`).
- The bulk-ingest lock failing in a way that corrupts the LanceDB tables or the SQLite ledger.

## Handling your data

- Everything runs locally: embeddings and reranking use fastembed (ONNX) on your CPU, and the index lives in `data/lancedb`. No note text is sent to a hosted service.
- The first run downloads the embedding and reranker models (about 300 MB) through fastembed.
- `knowledge/` and `data/` hold your notes and their index; keep them out of git (both are git-ignored).
