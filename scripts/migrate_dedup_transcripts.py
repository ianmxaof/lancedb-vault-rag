#!/usr/bin/env python3
"""One-shot in-place migration: text_hash dedup + move transcripts to their own table.

Equivalent to a full re-ingest under the new ingester rules, without
re-embedding (vectors are copied as-is):

  * every row gets ``text_hash`` (scripts.rag_routing.text_hash)
  * obsidian_raw rows matching the transcript rule move to obsidian_transcripts
  * exact duplicates are dropped: within each table, and raw rows whose text
    already lives in obsidian_curated (curated wins)
  * FTS index re-created, tables compacted

Runs under ``ingest_lock`` and refuses to run without ``--backup-to``.

  py scripts/migrate_dedup_transcripts.py --dry-run
  py scripts/migrate_dedup_transcripts.py --backup-to data/lancedb_backup_YYYYMMDD_pre_dedup
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402

from scripts.config import LANCE_DB_PATH, OBSIDIAN_CURATED_COLLECTION, OBSIDIAN_RAW_COLLECTION  # noqa: E402
from scripts.rag_routing import TRANSCRIPT_COLLECTION, is_transcript, text_hash  # noqa: E402


def _with_hash(tbl: pa.Table) -> pa.Table:
    hashes = pa.array([text_hash(t or "") for t in tbl.column("text").to_pylist()], type=pa.string())
    if "text_hash" in tbl.column_names:
        return tbl.set_column(tbl.column_names.index("text_hash"), "text_hash", hashes)
    return tbl.append_column("text_hash", hashes)


def _dedup(tbl: pa.Table, exclude: set[str]) -> tuple[pa.Table, set[str]]:
    keep, seen = [], set(exclude)
    for i, h in enumerate(tbl.column("text_hash").to_pylist()):
        if h in seen:
            continue
        seen.add(h)
        keep.append(i)
    return tbl.take(pa.array(keep, type=pa.int64())), seen - set(exclude)


def _transcript_mask(tbl: pa.Table) -> pa.Array:
    src = tbl.column("source").to_pylist() if "source" in tbl.column_names else [None] * tbl.num_rows
    typ = tbl.column("type").to_pylist() if "type" in tbl.column_names else [None] * tbl.num_rows
    return pa.array([is_transcript({"source": s, "type": t}) for s, t in zip(src, typ)])


def plan(db) -> dict:
    curated = _with_hash(db.open_table(OBSIDIAN_CURATED_COLLECTION).to_arrow())
    raw = _with_hash(db.open_table(OBSIDIAN_RAW_COLLECTION).to_arrow())
    mask = _transcript_mask(raw)
    transcripts = raw.filter(mask)
    raw_rest = raw.filter(pc.invert(mask))
    if TRANSCRIPT_COLLECTION in db.table_names():
        existing = _with_hash(db.open_table(TRANSCRIPT_COLLECTION).to_arrow())
        transcripts = pa.concat_tables([existing, transcripts], promote_options="default")

    curated_d, curated_hashes = _dedup(curated, set())
    raw_d, _ = _dedup(raw_rest, curated_hashes)
    tr_d, _ = _dedup(transcripts, set())
    return {
        "before": {"curated": curated.num_rows, "raw": raw.num_rows},
        "after": {"curated": curated_d.num_rows, "raw": raw_d.num_rows, "transcripts": tr_d.num_rows},
        "tables": {
            OBSIDIAN_CURATED_COLLECTION: curated_d,
            OBSIDIAN_RAW_COLLECTION: raw_d,
            TRANSCRIPT_COLLECTION: tr_d,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backup-to", type=Path)
    args = ap.parse_args()

    import lancedb

    from scripts.compact_obsidian_lancedb import _row_counts, compact_table, ensure_fts_index
    from scripts.obsidian_bulk_ingest import ingest_lock

    if not args.dry_run and not args.backup_to:
        raise SystemExit("--backup-to is required (overwrite + version cleanup is irreversible)")

    with ingest_lock():
        db = lancedb.connect(str(LANCE_DB_PATH))
        result = plan(db)
        print(f"before={result['before']} after={result['after']}")
        if args.dry_run:
            return 0

        dest = Path(args.backup_to)
        if dest.exists():
            raise SystemExit(f"backup target already exists: {dest}")
        shutil.copytree(LANCE_DB_PATH, dest)
        live, copy = _row_counts(LANCE_DB_PATH), _row_counts(dest)
        print(f"backup {dest} verify live={live} copy={copy}")
        if live != copy:
            raise SystemExit("backup row counts differ from live; refusing migration")

        for name, data in result["tables"].items():
            table = db.create_table(name, data, mode="overwrite")
            ensure_fts_index(table)
            compact_table(table, delete_unverified=True)
            print(f"  {name}: rows={table.count_rows()} indices={[i.name for i in table.list_indices()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
