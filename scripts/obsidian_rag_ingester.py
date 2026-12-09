"""
Obsidian RAG Ingester (Reference-Class Edition)
------------------------------------------------
Watch-folder pipeline for Obsidian vault with metadata-aware chunking,
hybrid BM25+vector search, SQLite ledger deduplication, and TOON serialization.

Features:
- Watches Manual/ and Auto/ folders selectively
- Extracts YAML frontmatter with graceful fallback
- SQLite ledger for 100% correct deduplication
- Heading-based chunking with overlap
- Pre-computed chunk summaries via Ollama
- fastembed for 3-6x faster embeddings
- LanceDB with hybrid BM25+vector index
- Separate curated vs raw collections
- Multi-process embedding queue
"""

import gc
import hashlib
import logging
import os
import sys
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Import configuration
from scripts.config import (
    OBSIDIAN_WATCH_DIRS,
    OBSIDIAN_EXCLUDE_DIRS,
    OBSIDIAN_RECURSIVE,
    OBSIDIAN_CHUNK_OVERLAP,
    OBSIDIAN_MIN_CHUNK_SIZE,
    OBSIDIAN_EMBED_MODEL,
    OBSIDIAN_EMBED_MULTILINGUAL,
    USE_LANCEDB,
    LANCE_DB_PATH,
    ENABLE_HYBRID_SEARCH,
    TANTIVY_INDEX_PATH,
    OBSIDIAN_CURATED_COLLECTION,
    OBSIDIAN_RAW_COLLECTION,
    PROMPTS_CURATED_COLLECTION,
    ENABLE_HASH_DEDUP,
    INGESTION_LEDGER_PATH,
    USE_LLMLINGUA,
    USE_TOON_SERIALIZATION,
    PRE_COMPUTE_CHUNK_SUMMARIES,
    CHUNK_SUMMARY_MODEL,
    CHUNK_SUMMARY_MAX_TOKENS,
    EMBEDDING_BATCH_SIZE,
    MAX_EMBED_CHARS,
    MAX_INGEST_BODY_CHARS,
    MAX_INGEST_CHUNKS_PER_NOTE,
    MEMORY_SAFE_MAX_CHUNKS,
    OLLAMA_API_BASE,
    config
)

# Import Obsidian modules
from scripts.obsidian_metadata import extract_all_metadata, strip_frontmatter
from scripts.obsidian_chunker import chunk_by_headings, generate_obsidian_uri, split_oversized_chunks
from scripts.obsidian_ledger import IngestionLedger
from scripts.rag_routing import TRANSCRIPT_COLLECTION, is_transcript, text_hash

# Try importing optional dependencies
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    logger.warning("watchdog not available. Install with: pip install watchdog")

try:
    import lancedb
    import pyarrow as pa
    LANCEDB_AVAILABLE = True
    PYARROW_AVAILABLE = True
except ImportError:
    LANCEDB_AVAILABLE = False
    PYARROW_AVAILABLE = False
    logger.error("lancedb and pyarrow are required. Install with: pip install lancedb pyarrow")

try:
    from fastembed import TextEmbedding
    FASTEMBED_AVAILABLE = True
except ImportError:
    FASTEMBED_AVAILABLE = False
    logger.error("fastembed not available. Install with: pip install fastembed")

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    logger.warning("httpx not available for Ollama API calls")

try:
    from llmlingua import PromptCompressor
    LLMLINGUA_AVAILABLE = True
except ImportError:
    LLMLINGUA_AVAILABLE = False
    logger.warning("llmlingua not available. Install with: pip install llmlingua")

try:
    import toon
    TOON_AVAILABLE = True
except ImportError:
    TOON_AVAILABLE = False
    logger.warning("toon not available. Install with: pip install toon")


class ObsidianIngester:
    """Main ingester class for Obsidian notes."""
    
    def __init__(
        self,
        *,
        embed_batch_size: int | None = None,
        max_chunks_per_note: int | None = None,
        max_body_chars: int | None = None,
    ):
        """Initialize ingester with all components."""
        self.ledger = IngestionLedger(INGESTION_LEDGER_PATH)
        self.embedder = None
        self.db = None
        self.curated_table = None
        self.raw_table = None
        self.compressor = None
        self.embed_batch_size = max(1, embed_batch_size or EMBEDDING_BATCH_SIZE)
        self.max_chunks_per_note = max_chunks_per_note
        self.max_body_chars = max_body_chars
        
        self._init_embedder()
        self._init_database()
        if USE_LLMLINGUA and LLMLINGUA_AVAILABLE:
            self._init_compressor()
    
    def _init_embedder(self):
        """Initialize fastembed embedder."""
        if not FASTEMBED_AVAILABLE:
            raise ImportError("fastembed is required. Install with: pip install fastembed")
        
        model_name = OBSIDIAN_EMBED_MODEL
        if OBSIDIAN_EMBED_MULTILINGUAL and ":multilingual" not in model_name:
            model_name = f"{model_name}:multilingual"
        
        logger.info(f"Initializing fastembed with model: {model_name}")
        threads = max(1, int(os.getenv("EMBEDDING_THREADS", "1")))
        self.embedder = TextEmbedding(model_name=model_name, threads=threads)
        logger.info("Embedder initialized successfully (threads=%s)", threads)
    
    def _init_database(self):
        """Initialize LanceDB with hybrid search."""
        if not LANCEDB_AVAILABLE:
            raise ImportError("lancedb is required. Install with: pip install lancedb")
        
        LANCE_DB_PATH.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Connecting to LanceDB at {LANCE_DB_PATH}")
        self.db = lancedb.connect(str(LANCE_DB_PATH))
        
        # Create or get curated collection
        try:
            self.curated_table = self.db.open_table(OBSIDIAN_CURATED_COLLECTION)
            logger.info(f"Opened curated collection: {OBSIDIAN_CURATED_COLLECTION}")
        except Exception:
            logger.info(f"Curated collection {OBSIDIAN_CURATED_COLLECTION} will be created on first insert")
            self.curated_table = None
        
        # Create or get raw collection
        try:
            self.raw_table = self.db.open_table(OBSIDIAN_RAW_COLLECTION)
            logger.info(f"Opened raw collection: {OBSIDIAN_RAW_COLLECTION}")
        except Exception:
            logger.info(f"Raw collection {OBSIDIAN_RAW_COLLECTION} will be created on first insert")
            self.raw_table = None
        
        try:
            self.transcripts_table = self.db.open_table(TRANSCRIPT_COLLECTION)
        except Exception:
            self.transcripts_table = None

        # Create or get prompts_curated collection (for Prompt RAG Layer)
        try:
            self.prompts_table = self.db.open_table(PROMPTS_CURATED_COLLECTION)
            logger.info(f"Opened prompts collection: {PROMPTS_CURATED_COLLECTION}")
        except Exception:
            logger.info(f"Prompts collection {PROMPTS_CURATED_COLLECTION} will be created on first insert")
            self.prompts_table = None
    
    def _init_compressor(self):
        """Initialize LLMLingua-2 compressor."""
        if LLMLINGUA_AVAILABLE:
            logger.info("Initializing LLMLingua-2 compressor")
            self.compressor = PromptCompressor(
                model_name="NousResearch/LLMLingua-2-xlm-roberta-large-meetingbank"
            )
            logger.info("Compressor initialized")
    
    def _compute_chunk_summary(self, chunk_text: str) -> Optional[str]:
        """Pre-compute chunk summary via Ollama."""
        if not PRE_COMPUTE_CHUNK_SUMMARIES or not HTTPX_AVAILABLE:
            return None
        
        try:
            import httpx
            
            # Truncate to reasonable length for summary
            text = chunk_text[:2000] if len(chunk_text) > 2000 else chunk_text
            
            response = httpx.post(
                f"{OLLAMA_API_BASE.replace('/api', '')}/api/generate",
                json={
                    "model": CHUNK_SUMMARY_MODEL,
                    "prompt": f"Summarize this in one sentence: {text}",
                    "stream": False,
                    "options": {
                        "num_predict": CHUNK_SUMMARY_MAX_TOKENS
                    }
                },
                timeout=10.0
            )
            
            if response.status_code == 200:
                result = response.json()
                summary = result.get("response", "").strip()
                return summary[:200]  # Limit summary length
        except Exception as e:
            logger.warning(f"Failed to generate chunk summary: {e}")
        
        return None
    
    def _align_arrow_table_to_existing(self, table, table_data: pa.Table) -> pa.Table:
        """Match an existing Lance table schema (fill missing metadata columns with '')."""
        arrays = []
        row_count = table_data.num_rows
        for field in table.schema:
            name = field.name
            if name in table_data.schema.names:
                arrays.append(table_data[name])
            else:
                arrays.append(pa.array([""] * row_count, type=pa.string()))
        return pa.Table.from_arrays(arrays, schema=table.schema)

    def _chunks_to_arrow_table(
        self,
        chunk_batch: list[dict],
        embeddings: list,
        metadata_keys: set[str],
    ) -> pa.Table:
        """Build a pyarrow table for one embed batch (bounded memory)."""
        if not PYARROW_AVAILABLE:
            raise ImportError("pyarrow is required for LanceDB. Install with: pip install pyarrow")

        vectors = [emb.tolist() if hasattr(emb, "tolist") else list(emb) for emb in embeddings]
        texts = [c["text"] for c in chunk_batch]
        sorted_keys = sorted(metadata_keys)
        metadata_dict: dict[str, list[str]] = {}
        for key in sorted_keys:
            values: list[str] = []
            for chunk in chunk_batch:
                value = chunk["metadata"].get(key)
                if isinstance(value, list):
                    values.append(", ".join(str(v) for v in value))
                elif value is None:
                    values.append("")
                else:
                    values.append(str(value))
            metadata_dict[key] = values

        schema_fields = [
            pa.field("vector", pa.list_(pa.float32())),
            pa.field("text", pa.string()),
        ]
        for key in sorted_keys:
            schema_fields.append(pa.field(key, pa.string()))
        schema = pa.schema(schema_fields)

        arrays = [
            pa.array(vectors, type=pa.list_(pa.float32())),
            pa.array(texts, type=pa.string()),
        ]
        for key in sorted_keys:
            arrays.append(pa.array(metadata_dict[key], type=pa.string()))
        return pa.Table.from_arrays(arrays, schema=schema)

    def _pending_rows(self) -> dict:
        buf = getattr(self, "_row_buffer", None)
        if buf is None:
            buf = self._row_buffer = {"curated": [], "raw": [], "transcripts": []}
        return buf

    def _flush_chunk_batch(
        self,
        batch: list[dict],
        metadata_keys: set[str],
        *,
        trust_level: str,
        batch_label: str = "",
    ) -> int:
        """Embed one batch (bounded RAM) and buffer rows; clears batch in-place.

        Nothing is written here: ``_commit_note_rows`` does a single Lance add per
        note, so memory-safe batch=1 no longer creates one fragment per chunk.
        """
        if not batch:
            return 0

        for item in batch:
            metadata_keys.update(item["metadata"].keys())

        texts = [c["text"] for c in batch]
        # Cap embed input length — huge mermaid/code sections explode ONNX RAM on CPU
        embed_cap = MAX_EMBED_CHARS
        embed_texts = [
            (t[:embed_cap] if embed_cap and len(t) > embed_cap else t) for t in texts
        ]
        embeddings = list(self.embedder.embed(embed_texts))
        rows = self._pending_rows()[trust_level]
        for item, emb in zip(batch, embeddings):
            vec = emb.tolist() if hasattr(emb, "tolist") else list(emb)
            rows.append((item, vec))

        count = len(batch)
        batch.clear()
        del texts, embed_texts, embeddings
        gc.collect()
        return count

    @staticmethod
    def _file_where(file_path: Path) -> str:
        """SQL filter matching a note's rows by source_file (relative or resolved)."""
        variants = {str(file_path)}
        try:
            variants.add(str(file_path.resolve()))
        except OSError:
            pass
        quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in sorted(variants))
        return f"source_file IN ({quoted})"

    _TARGETS = {
        "curated": ("curated_table", OBSIDIAN_CURATED_COLLECTION),
        "raw": ("raw_table", OBSIDIAN_RAW_COLLECTION),
        "transcripts": ("transcripts_table", TRANSCRIPT_COLLECTION),
    }

    def _target_table(self, target: str):
        attr, _ = self._TARGETS[target]
        return getattr(self, attr, None)

    def _existing_hashes(self, table, hashes: list[str]) -> set[str]:
        """Hashes already stored in ``table`` (other files; caller deleted this file first)."""
        if table is None or not hashes or "text_hash" not in table.schema.names:
            return set()
        found: set[str] = set()
        for i in range(0, len(hashes), 200):
            part = hashes[i : i + 200]
            where = "text_hash IN (" + ", ".join(f"'{h}'" for h in part) + ")"
            try:
                df = table.search().where(where).select(["text_hash"]).limit(None).to_arrow()
                found.update(v for v in df.column("text_hash").to_pylist() if v)
            except Exception as exc:  # noqa: BLE001
                logger.warning("text_hash lookup failed: %s", exc)
        return found

    def _commit_note_rows(self, file_path: Path, target: str, metadata_keys: set[str]) -> int:
        """Replace this note's rows: hard-delete old rows (all tables), dedup, then ONE add.

        ``target`` is curated | raw | transcripts. Chunks whose normalized text hash
        already exists (in this note, or in another file's rows of the target table)
        are dropped.
        """
        rows = self._pending_rows()[target]
        self._delete_chunks_for_file(file_path)
        if not rows:
            return 0
        table = self._target_table(target)
        hashes = [text_hash(item["text"]) for item, _ in rows]
        seen = self._existing_hashes(table, sorted(set(hashes)))
        kept_items, kept_vecs = [], []
        for (item, vec), h in zip(rows, hashes):
            if h in seen:
                continue
            seen.add(h)
            item["metadata"]["text_hash"] = h
            kept_items.append(item)
            kept_vecs.append(vec)
        rows.clear()
        if not kept_items:
            return 0
        metadata_keys.add("text_hash")
        table_data = self._chunks_to_arrow_table(kept_items, kept_vecs, metadata_keys)
        attr, collection_name = self._TARGETS[target]
        if table is None:
            logger.info("Creating %s table (%d chunks)", collection_name, len(kept_items))
            setattr(self, attr, self.db.create_table(collection_name, table_data))
        else:
            table.add(self._align_arrow_table_to_existing(table, table_data))
        return len(kept_items)

    def _prepare_chunk_entry(
        self,
        chunk: dict,
        file_path: Path,
        trust_level: str,
    ) -> dict:
        chunk_text = chunk["text"]
        chunk_meta = chunk["metadata"].copy()
        chunk_meta["obsidian_uri"] = generate_obsidian_uri(
            str(file_path),
            chunk_meta.get("chunk_index", 0),
            chunk_meta.get("section"),
        )
        chunk_meta["trust_level"] = trust_level
        chunk_meta["deleted"] = "false"

        if PRE_COMPUTE_CHUNK_SUMMARIES:
            summary = self._compute_chunk_summary(chunk_text)
            if summary:
                chunk_meta["chunk_summary"] = summary

        if USE_LLMLINGUA and LLMLINGUA_AVAILABLE and self.compressor:
            try:
                compressed = self.compressor.compress_prompt(chunk_text)
                chunk_text = compressed if compressed else chunk_text
            except Exception as e:
                logger.warning(f"Compression failed: {e}")

        return {"text": chunk_text, "metadata": chunk_meta}

    def _is_crystallized_file(self, file_path: Path) -> bool:
        """
        Check if a file is a crystallized note (from Crystallize feature).
        
        Args:
            file_path: Path to markdown file
        
        Returns:
            True if file appears to be crystallized
        """
        try:
            content = file_path.read_text(encoding='utf-8', errors='ignore')
            # Check for crystallized indicators in frontmatter or filename
            if "crystallized" in content.lower()[:2000]:  # Check first 2KB for frontmatter
                # Check for crystallized tag or mode in frontmatter
                if "tags:" in content and "crystallized" in content:
                    return True
                if "mode:" in content and ("Raw Mode" in content or "RAG Mode" in content or "Auto-Fallback" in content):
                    return True
            # Check filename pattern
            if "_crystallized" in file_path.stem or "crystallized" in file_path.stem.lower():
                return True
        except Exception as e:
            logger.warning(f"Error checking if file is crystallized: {e}")
        
        return False
    
    def _delete_chunks_for_file(self, file_path: Path) -> int:
        """Hard-delete all chunks for ``file_path`` from curated + raw tables.

        Replaces the old soft-delete (which re-inserted ``deleted=true`` copies and
        left the live originals searchable). Returns the number of rows removed.
        """
        where = self._file_where(file_path)
        deleted_count = 0
        for target in self._TARGETS:
            table = self._target_table(target)
            if table is None:
                continue
            try:
                n = table.count_rows(where)
                if n:
                    table.delete(where)
                    deleted_count += n
            except Exception as e:  # noqa: BLE001
                logger.warning("Delete failed for %s: %s", file_path.name, e)
        return deleted_count

    @staticmethod
    def filter_deleted_chunks(results: List[Dict]) -> List[Dict]:
        """
        Filter out soft-deleted chunks from query results.
        
        This helper method should be used when querying LanceDB Obsidian collections
        to exclude chunks that have been soft-deleted.
        
        Args:
            results: List of result dictionaries from LanceDB query
        
        Returns:
            Filtered list excluding deleted chunks
        """
        return [r for r in results if r.get('deleted', 'false') != 'true']
    
    def reingest_single_file(self, file_path: Path, mark_as_curated: bool = False) -> Dict:
        """
        Re-ingest a single file, deleting old chunks first.
        Used for Memory Editor feature when crystallized files are edited.
        
        Args:
            file_path: Path to file to re-ingest
            mark_as_curated: Force mark as curated (for edited crystallized files)
        
        Returns:
            Dictionary with processing results
        """
        logger.info(f"🧠 Re-ingesting edited file: {file_path.name}")
        
        # Delete old chunks
        deleted_count = self._delete_chunks_for_file(file_path)
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} old chunks for {file_path.name}")
        
        # Clear from ledger to force re-ingestion
        self.ledger.clear_file(file_path)
        
        # Process with force flag to ensure re-ingestion
        result = self.process_note(file_path, force=True)
        
        # If mark_as_curated, ensure it goes to curated collection
        if mark_as_curated and result.get("status") == "success":
            result["trust_level"] = "curated"
            logger.info(f"Marked {file_path.name} as curated after edit")
        
        return result
    
    def _determine_trust_level(self, metadata: Dict, file_path: Path) -> str:
        """Determine trust level (curated vs raw) based on source and confidence."""
        # Manual folder = curated
        if "Manual" in str(file_path):
            return "curated"
        
        # Crystallized files are always curated (high-value user-curated content)
        if self._is_crystallized_file(file_path):
            return "curated"
        
        # Check confidence in metadata
        confidence = metadata.get("confidence", "")
        if isinstance(confidence, str):
            confidence = confidence.lower()
            if confidence in ["high", "very high", "confirmed"]:
                return "curated"
        
        # Default to raw for Auto/ folder and low confidence
        return "raw"
    
    def process_note(self, file_path: Path, force: bool = False) -> Dict:
        """
        Process a single Obsidian note.
        
        Args:
            file_path: Path to markdown file
            force: Force re-ingestion even if hash matches
        
        Returns:
            Dictionary with processing results
        """
        if not file_path.exists() or file_path.suffix != ".md":
            return {"status": "skipped", "reason": "not_markdown"}
        
        # Check ledger for deduplication
        if not force and ENABLE_HASH_DEDUP:
            should_reingest, stored_hash = self.ledger.should_reingest(file_path)
            if not should_reingest:
                logger.info(f"Skipping {file_path.name} (hash unchanged)")
                return {"status": "skipped", "reason": "hash_unchanged", "hash": stored_hash}
        
        try:
            # Extract metadata
            metadata = extract_all_metadata(file_path)
            
            # Read content
            content = file_path.read_text(encoding='utf-8')
            body = strip_frontmatter(content)
            del content

            max_body = self.max_body_chars
            if max_body and len(body) > max_body:
                logger.warning(
                    "Truncating %s body %d -> %d chars for ingest memory",
                    file_path.name,
                    len(body),
                    max_body,
                )
                body = body[:max_body] + "\n\n…[truncated for ingest memory]…\n"
            
            # Determine trust level; transcripts go to their own low-priority table
            trust_level = self._determine_trust_level(metadata, file_path)
            target = "transcripts" if is_transcript(metadata) else trust_level
            
            # Chunk by headings
            chunks = chunk_by_headings(
                body,
                metadata,
                overlap=OBSIDIAN_CHUNK_OVERLAP,
                min_chunk_size=OBSIDIAN_MIN_CHUNK_SIZE
            )
            del body

            chunks = split_oversized_chunks(
                chunks,
                max_chars=MAX_EMBED_CHARS,
                overlap=min(120, OBSIDIAN_CHUNK_OVERLAP),
            )

            max_chunks = self.max_chunks_per_note
            if max_chunks is None and MAX_INGEST_CHUNKS_PER_NOTE:
                max_chunks = MAX_INGEST_CHUNKS_PER_NOTE
            if max_chunks and len(chunks) > max_chunks:
                logger.warning(
                    "Truncating %s %d -> %d chunks for ingest memory",
                    file_path.name,
                    len(chunks),
                    max_chunks,
                )
                chunks = chunks[:max_chunks]
            
            if not chunks:
                logger.warning(f"No chunks created for {file_path.name}")
                return {"status": "skipped", "reason": "no_chunks"}

            pending: list[dict] = []
            metadata_keys: set[str] = set()
            inserted = 0
            total_chunks = len(chunks)
            logger.info(
                "Embedding %s: %d chunks (batch=%d, embed_cap=%d)",
                file_path.name,
                total_chunks,
                self.embed_batch_size,
                MAX_EMBED_CHARS,
            )

            for idx, chunk in enumerate(chunks):
                pending.append(self._prepare_chunk_entry(chunk, file_path, trust_level))
                if len(pending) >= self.embed_batch_size:
                    self._flush_chunk_batch(
                        pending,
                        metadata_keys,
                        trust_level=target,
                        batch_label=f"{file_path.name} {idx + 1}/{total_chunks}",
                    )

            self._flush_chunk_batch(
                pending,
                metadata_keys,
                trust_level=target,
                batch_label=f"{file_path.name} tail",
            )
            inserted = self._commit_note_rows(file_path, target, metadata_keys)
            del chunks, pending, metadata_keys
            gc.collect()

            # Record in ledger
            self.ledger.record_ingestion(file_path, inserted)
            
            logger.info(f"Ingested {file_path.name}: {inserted} chunks ({trust_level})")
            
            return {
                "status": "success",
                "chunks": inserted,
                "trust_level": trust_level,
                "file": str(file_path)
            }
            
        except Exception as e:
            for rows in self._pending_rows().values():
                rows.clear()
            logger.error(f"Failed to process {file_path}: {e}", exc_info=True)
            return {"status": "error", "error": str(e), "file": str(file_path)}


class NoteHandler(FileSystemEventHandler):
    """Watchdog event handler for file changes."""
    
    def __init__(self, ingester: ObsidianIngester):
        self.ingester = ingester
        self.processed_files = set()
    
    def on_created(self, event):
        """Handle file creation."""
        if not event.is_directory:
            self._process_file(Path(event.src_path))
    
    def on_modified(self, event):
        """Handle file modification."""
        if not event.is_directory:
            file_path = Path(event.src_path)
            # Check if this is a crystallized file being edited
            if self.ingester._is_crystallized_file(file_path):
                logger.info(f"🧠 Detected edit to crystallized file: {file_path.name}")
                # Re-ingest with curated status
                result = self.ingester.reingest_single_file(file_path, mark_as_curated=True)
                if result.get("status") == "success":
                    logger.info(f"✅ Memory updated: {file_path.name} (your edit was learned)")
                    # Could add notification here if Streamlit is running
                    self._notify_memory_update(file_path)
                else:
                    logger.warning(f"Failed to update memory for {file_path.name}: {result.get('error', 'unknown')}")
            else:
                # Normal file modification
                self._process_file(file_path)
    
    def on_deleted(self, event):
        """Handle file deletion."""
        if not event.is_directory:
            file_path = Path(event.src_path)
            if file_path.suffix == ".md":
                self._handle_file_deleted(file_path)
    
    def _handle_file_deleted(self, file_path: Path):
        """
        Handle file deletion - remove chunks and ledger entry.
        
        Args:
            file_path: Path to deleted file
        """
        # Check if file was previously ingested (query ledger)
        stored_hash = self.ingester.ledger.get_file_hash(file_path)
        if stored_hash is None:
            logger.debug(f"File {file_path.name} was not in ledger, skipping deletion")
            return
        
        logger.info(f"🗑️ Detected deletion of ingested file: {file_path.name}")
        
        # Delete chunks from vector store
        deleted_count = self.ingester._delete_chunks_for_file(file_path)
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} chunks for {file_path.name}")
        
        # Remove from ingestion ledger
        self.ingester.ledger.clear_file(file_path)
        logger.info(f"✅ Removed {file_path.name} from ledger (ghost memory deleted)")
    
    def _notify_memory_update(self, file_path: Path):
        """Notify user that memory was updated (placeholder for future integration)."""
        # This could integrate with Streamlit notifications or system notifications
        # For now, just log it
        logger.info(f"🧠 Memory updated notification: {file_path.name}")
    
    def _process_file(self, file_path: Path):
        """Process a file if it matches criteria."""
        # Check if it's a markdown file
        if file_path.suffix != ".md":
            return
        
        # Check if in excluded directories
        for exclude_dir in OBSIDIAN_EXCLUDE_DIRS:
            if exclude_dir in str(file_path):
                return
        
        # Check if in watch directories
        in_watch_dir = False
        for watch_dir in OBSIDIAN_WATCH_DIRS:
            watch_path = Path(config.ROOT) / watch_dir
            try:
                file_path.relative_to(watch_path)
                in_watch_dir = True
                break
            except ValueError:
                continue
        
        if not in_watch_dir:
            return
        
        # Process file
        result = self.ingester.process_note(file_path)
        logger.info(f"Processed {file_path.name}: {result.get('status', 'unknown')}")


def main():
    """Main entry point."""
    logger.info("Starting Obsidian RAG Ingester (Reference-Class Edition)")
    
    # Check dependencies
    if not WATCHDOG_AVAILABLE:
        logger.error("watchdog is required. Install with: pip install watchdog")
        sys.exit(1)
    
    if not LANCEDB_AVAILABLE:
        logger.error("lancedb is required. Install with: pip install lancedb")
        sys.exit(1)
    
    if not FASTEMBED_AVAILABLE:
        logger.error("fastembed is required. Install with: pip install fastembed")
        sys.exit(1)
    
    # Initialize ingester
    ingester = ObsidianIngester()
    
    # Setup watchdog
    event_handler = NoteHandler(ingester)
    observer = Observer()
    
    # Watch all specified directories
    for watch_dir in OBSIDIAN_WATCH_DIRS:
        watch_path = Path(config.ROOT) / watch_dir
        if watch_path.exists():
            observer.schedule(event_handler, str(watch_path), recursive=OBSIDIAN_RECURSIVE)
            logger.info(f"Watching: {watch_path}")
        else:
            logger.warning(f"Watch directory does not exist: {watch_path}")
    
    observer.start()
    logger.info("Observer started. Press Ctrl+C to stop.")
    
    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopping observer...")
        observer.stop()
    
    observer.join()
    logger.info("Observer stopped.")


if __name__ == "__main__":
    main()

