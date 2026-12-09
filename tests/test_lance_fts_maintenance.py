"""FTS index on `text`: created idempotently, and stays current after later adds."""

from __future__ import annotations

import pyarrow as pa
import pytest

lancedb = pytest.importorskip("lancedb")

from scripts.compact_obsidian_lancedb import compact_table, ensure_fts_index, has_fts_index


def _rows(texts):
    return pa.table({
        "vector": pa.array([[0.1, 0.2, 0.3, 0.4]] * len(texts), type=pa.list_(pa.float32())),
        "text": pa.array(texts, type=pa.string()),
    })


def _fts(table, q):
    return table.search(q, query_type="fts").limit(10).to_pandas()["text"].tolist()


def test_ensure_fts_index_idempotent_and_searchable(tmp_path):
    db = lancedb.connect(str(tmp_path))
    t = db.create_table("t", _rows(["worker restart flakiness notes", "image overlay pipeline"]))
    assert not has_fts_index(t)
    assert ensure_fts_index(t) is True
    assert has_fts_index(t)
    assert ensure_fts_index(t) is False  # already there, no rebuild
    assert any("worker" in x for x in _fts(t, "worker"))


def test_rows_added_after_index_are_found_and_folded_by_optimize(tmp_path):
    db = lancedb.connect(str(tmp_path))
    t = db.create_table("t", _rows(["alpha baseline row"]))
    ensure_fts_index(t)
    t.add(_rows(["model routing fallback"]))
    assert any("routing" in x for x in _fts(t, "routing")), "unindexed tail must still be searched"
    compact_table(t)
    stats = t.index_stats(next(i.name for i in t.list_indices()))
    assert stats.num_unindexed_rows == 0
    assert any("routing" in x for x in _fts(t, "routing"))


def test_compact_table_merges_new_fragment_when_fts_index_exists(tmp_path):
    """Lance won't merge indexed + unindexed fragments in one pass; compact_table must finish to 1."""
    db = lancedb.connect(str(tmp_path))
    t = db.create_table("t", _rows(["alpha baseline row", "beta row"]))
    ensure_fts_index(t)
    compact_table(t)
    t.delete("text = 'beta row'")
    t.add(_rows(["gamma new row"]))
    compact_table(t)
    assert t.stats()["fragment_stats"]["num_fragments"] == 1
