#!/usr/bin/env python3
"""Compact the nomic Obsidian LanceDB and drop leftover versions.

The live vectors stay. Uncompacted _transactions are what ballooned this
folder to multiple GB for ~12k chunks.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.config import LANCE_DB_PATH  # noqa: E402


def _dir_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for fp in path.rglob("*"):
        if fp.is_file():
            total += fp.stat().st_size
    return total / (1024 * 1024)


def has_fts_index(table, column: str = "text") -> bool:
    for idx in table.list_indices():
        kind = str(getattr(idx, "index_type", "")).lower()
        cols = list(getattr(idx, "columns", []) or [])
        if column in cols and ("fts" in kind or "inverted" in kind):
            return True
    return False


def ensure_fts_index(table, column: str = "text") -> bool:
    """Create the native FTS index on ``column`` if missing. Returns True when created.

    Rows added later are still searched (flat over the unindexed tail) and
    ``optimize()`` folds them into the index, so no per-ingest rebuild is needed.
    """
    if column not in table.schema.names or has_fts_index(table, column):
        return False
    # create_fts_index is deprecated (0.25+) but still the sync API that takes a column name.
    table.create_fts_index(column, use_tantivy=False, replace=False)
    return True


def _num_fragments(table) -> int:
    try:
        st = table.stats()
        st = st if isinstance(st, dict) else dict(st)
        frag = st.get("fragment_stats") or {}
        frag = frag if isinstance(frag, dict) else dict(frag)
        return int(frag.get("num_fragments", 0))
    except Exception:  # noqa: BLE001
        return 0


def compact_table(table, *, delete_unverified: bool = False) -> str:
    """Compact fragments, fold new rows into indices, drop old versions.

    ``delete_unverified`` is only safe while holding ``ingest_lock`` (no other writer).
    """
    optimize = getattr(table, "optimize", None)
    if callable(optimize):
        optimize(cleanup_older_than=timedelta(seconds=0), delete_unverified=delete_unverified)
        # Lance won't merge indexed and not-yet-indexed fragments in one pass; the
        # first optimize folds new rows into the FTS index, a second one merges them.
        passes = 1
        if _num_fragments(table) > 1:
            optimize(cleanup_older_than=timedelta(seconds=0), delete_unverified=delete_unverified)
            passes = 2
        return f"optimize(cleanup_older_than=0, delete_unverified={delete_unverified}) x{passes}"
    compact = getattr(table, "compact_files", None)
    if callable(compact):
        compact()
        cleanup = getattr(table, "cleanup_old_versions", None)
        if callable(cleanup):
            cleanup(older_than=timedelta(seconds=0))
        return "compact_files+cleanup_old_versions"
    raise RuntimeError("This LanceDB build has no optimize/compact_files API")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compact nomic Obsidian LanceDB")
    parser.add_argument(
        "--delete-legacy-bge",
        action="store_true",
        help="Delete unused 384-d data/lancedb_obsidian (not nomicq)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--backup-to",
        type=Path,
        help="Copy the whole LanceDB dir here (under the ingest lock) before cleanup; "
        "aborts if the copy's row counts differ from the live tables",
    )
    args = parser.parse_args()

    print(f"nomicq path: {LANCE_DB_PATH}")
    print(f"nomicq size before: {_dir_mb(LANCE_DB_PATH):.1f} MB")
    if args.dry_run:
        return 0

    from scripts.obsidian_bulk_ingest import ingest_lock

    # Hold the same lock as obsidian_bulk_ingest (and any scheduled sync job) so no
    # writer races the backup copy or the irreversible version cleanup.
    with ingest_lock():
        return _compact_locked(args)


def _row_counts(path: Path) -> dict:
    import lancedb

    db = lancedb.connect(str(path))
    return {n: db.open_table(n).count_rows() for n in _list_names(db)}


def _list_names(db) -> list:
    listed = db.list_tables()
    names = list(getattr(listed, "tables", None) or [])
    if not names and hasattr(db, "table_names"):
        names = list(db.table_names())
    return names


def _compact_locked(args) -> int:
    import lancedb

    if args.backup_to:
        dest = Path(args.backup_to)
        if dest.exists():
            raise SystemExit(f"backup target already exists: {dest}")
        print(f"backing up {LANCE_DB_PATH} -> {dest}")
        shutil.copytree(LANCE_DB_PATH, dest)
        live, copy = _row_counts(LANCE_DB_PATH), _row_counts(dest)
        print(f"backup verify live={live} copy={copy}")
        if live != copy:
            raise SystemExit("backup row counts differ from live; refusing cleanup")

    db = lancedb.connect(str(LANCE_DB_PATH))
    for name in _list_names(db):
        if not isinstance(name, str):
            raise TypeError(f"unexpected table name {name!r}")
        table = db.open_table(name)
        rows = table.count_rows() if hasattr(table, "count_rows") else "?"
        created = ensure_fts_index(table)
        method = compact_table(table, delete_unverified=True)
        print(f"  {name}: rows={rows} fts_created={created} compacted via {method}")

    print(f"nomicq size after: {_dir_mb(LANCE_DB_PATH):.1f} MB")

    legacy = _ROOT / "data" / "lancedb_obsidian"
    if args.delete_legacy_bge and legacy.exists():
        print(f"deleting unused bge index {legacy} ({_dir_mb(legacy):.1f} MB)")
        shutil.rmtree(legacy)
        print("legacy bge index gone")
    elif args.delete_legacy_bge:
        print(f"legacy bge index already absent: {legacy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
