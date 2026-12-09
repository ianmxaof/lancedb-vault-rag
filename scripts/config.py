"""Settings for lancedb-vault-rag. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


ROOT = Path(__file__).resolve().parent.parent
config = SimpleNamespace(ROOT=ROOT)


def resolve_obsidian_vault_path() -> Path:
    raw = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
    return Path(raw).expanduser().resolve() if raw else (ROOT / "knowledge" / "notes").resolve()


def resolve_obsidian_vault_name() -> str:
    return (os.getenv("OBSIDIAN_VAULT_NAME") or "").strip() or resolve_obsidian_vault_path().name


# Folders (relative to ROOT) the ingester walks, and folders it skips.
OBSIDIAN_WATCH_DIRS = [d for d in os.getenv("OBSIDIAN_WATCH_DIRS", "knowledge/notes/").split(",") if d]
OBSIDIAN_EXCLUDE_DIRS = [".obsidian/", ".trash/", "templates/"]
OBSIDIAN_RECURSIVE = True
OBSIDIAN_CHUNK_OVERLAP = 150  # characters
OBSIDIAN_MIN_CHUNK_SIZE = 200  # characters

# Embeddings + rerank (fastembed, ONNX, CPU-friendly)
OBSIDIAN_EMBED_MODEL = os.getenv("OBSIDIAN_EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5-Q")
OBSIDIAN_EMBED_MULTILINGUAL = False
USE_RERANKER = _flag("USE_RERANKER", True)
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "jinaai/jina-reranker-v1-turbo-en")

# Storage
USE_LANCEDB = True
LANCE_DB_PATH = Path(os.getenv("LANCE_DB_PATH", str(ROOT / "data" / "lancedb")))
ENABLE_HYBRID_SEARCH = True  # vector + native full-text search
TANTIVY_INDEX_PATH = ROOT / "data" / "tantivy"
OBSIDIAN_CURATED_COLLECTION = "obsidian_curated"
OBSIDIAN_RAW_COLLECTION = "obsidian_raw"
PROMPTS_CURATED_COLLECTION = os.getenv("PROMPTS_CURATED_COLLECTION", "prompts_curated")
ENABLE_HASH_DEDUP = True  # skip re-embedding unchanged files
INGESTION_LEDGER_PATH = ROOT / "data" / "ingestion_ledger.db"

# Optional context compression / serialization (off by default: heavy extra dependencies)
USE_LLMLINGUA = _flag("USE_LLMLINGUA", False)
USE_TOON_SERIALIZATION = _flag("USE_TOON_SERIALIZATION", False)

# Optional per-chunk summaries via a local Ollama model
PRE_COMPUTE_CHUNK_SUMMARIES = _flag("PRE_COMPUTE_CHUNK_SUMMARIES", False)
CHUNK_SUMMARY_MODEL = os.getenv("CHUNK_SUMMARY_MODEL", "mistral:7b-instruct-q5_K_M")
CHUNK_SUMMARY_MAX_TOKENS = int(os.getenv("CHUNK_SUMMARY_MAX_TOKENS", "50"))
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434/api")

# Ingest limits (memory-safe mode keeps peak RAM flat on large vaults)
EMBEDDING_BATCH_SIZE = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "32")))
MAX_INGEST_BODY_CHARS = max(10_000, int(os.getenv("MAX_INGEST_BODY_CHARS", "120000")))
MAX_INGEST_CHUNKS_PER_NOTE = max(0, int(os.getenv("MAX_INGEST_CHUNKS_PER_NOTE", "0")))
MEMORY_SAFE_MAX_CHUNKS = max(20, int(os.getenv("MEMORY_SAFE_MAX_CHUNKS", "100")))
MAX_EMBED_CHARS = max(400, int(os.getenv("MAX_EMBED_CHARS", "1600")))
MEMORY_SAFE_EMBED_BATCH = max(1, int(os.getenv("MEMORY_SAFE_EMBED_BATCH", "1")))
