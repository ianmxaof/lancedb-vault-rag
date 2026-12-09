"""Ingester writes: one Lance commit per note, replace-by-file, no fragment growth."""

from __future__ import annotations

from pathlib import Path

import pytest

lancedb = pytest.importorskip("lancedb")

import scripts.obsidian_rag_ingester as ing_mod
from scripts.obsidian_rag_ingester import ObsidianIngester


class _FakeEmbedder:
    def embed(self, texts):
        for t in texts:
            yield [float(len(t) % 7), 1.0, 0.5, 0.25]


class _FakeLedger:
    def should_reingest(self, _p):
        return True, None

    def record_ingestion(self, *_a, **_k):
        pass

    def clear_file(self, *_a):
        pass


def _make_ingester(tmp_path: Path, batch: int = 1) -> ObsidianIngester:
    ing = ObsidianIngester.__new__(ObsidianIngester)
    ing.ledger = _FakeLedger()
    ing.embedder = _FakeEmbedder()
    ing.db = lancedb.connect(str(tmp_path / "db"))
    ing.curated_table = None
    ing.raw_table = None
    ing.prompts_table = None
    ing.transcripts_table = None
    ing.compressor = None
    ing.embed_batch_size = batch
    ing.max_chunks_per_note = None
    ing.max_body_chars = None
    return ing


def _note(tmp_path: Path, name: str, sections: int, salt: str = "") -> Path:
    body = "\n\n".join(
        f"## Section {i} {salt}\n" + (f"unique words {name} {i} {salt} " * 30) for i in range(sections)
    )
    fp = tmp_path / "notes" / name
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(f"---\ntitle: {name}\n---\n{body}\n", encoding="utf-8")
    return fp


@pytest.fixture(autouse=True)
def _no_side_models(monkeypatch):
    monkeypatch.setattr(ing_mod, "PRE_COMPUTE_CHUNK_SUMMARIES", False, raising=False)
    monkeypatch.setattr(ing_mod, "USE_LLMLINGUA", False, raising=False)


def _fragments(table) -> int:
    st = table.stats()
    st = st if isinstance(st, dict) else dict(st)
    frag = st["fragment_stats"]
    frag = frag if isinstance(frag, dict) else dict(frag)
    return int(frag["num_fragments"])


def test_one_commit_per_note_even_with_batch_size_1(tmp_path):
    ing = _make_ingester(tmp_path, batch=1)
    fp = _note(tmp_path, "a.md", sections=5)
    res = ing.process_note(fp, force=True)
    assert res["status"] == "success" and res["chunks"] >= 3
    table = ing.raw_table
    assert table.count_rows() == res["chunks"]
    assert _fragments(table) == 1, "memory-safe batch=1 must not create a fragment per chunk"


def test_reingest_replaces_rows_for_same_file(tmp_path):
    ing = _make_ingester(tmp_path)
    fp = _note(tmp_path, "b.md", sections=4)
    first = ing.process_note(fp, force=True)["chunks"]
    _note(tmp_path, "b.md", sections=2, salt="v2")
    second = ing.process_note(fp, force=True)["chunks"]
    rows = ing.raw_table.search().select(["source_file", "text"]).limit(None).to_pandas()
    assert len(rows) == second, (first, second, len(rows))
    assert rows["text"].str.contains("v2").all()


def test_delete_chunks_for_file_hard_deletes(tmp_path):
    ing = _make_ingester(tmp_path)
    keep = _note(tmp_path, "keep.md", sections=2)
    gone = _note(tmp_path, "gone's.md", sections=2)  # quote must be escaped
    ing.process_note(keep, force=True)
    n_gone = ing.process_note(gone, force=True)["chunks"]
    before = ing.raw_table.count_rows()
    assert ing._delete_chunks_for_file(gone) == n_gone
    assert ing.raw_table.count_rows() == before - n_gone


# --- #3 dedup + transcript routing -------------------------------------------------


def _note_meta(tmp_path: Path, name: str, front: str, body: str) -> Path:
    fp = tmp_path / "notes" / name
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(f"---\n{front}\n---\n{body}\n", encoding="utf-8")
    return fp


def test_transcript_notes_route_to_transcript_table(tmp_path):
    from scripts.rag_routing import TRANSCRIPT_COLLECTION

    ing = _make_ingester(tmp_path)
    body = "## Chat\n" + "agent said things about deploys " * 30
    fp = _note_meta(tmp_path, "t.md", "source: cursor-agent-transcript\ntype: dev-chat", body)
    res = ing.process_note(fp, force=True)
    assert res["status"] == "success"
    assert TRANSCRIPT_COLLECTION in ing.db.table_names()
    assert ing.db.open_table(TRANSCRIPT_COLLECTION).count_rows() == res["chunks"]
    assert ing.raw_table is None or ing.raw_table.count_rows() == 0


def test_cross_file_duplicate_chunks_are_skipped_and_hashed(tmp_path):
    ing = _make_ingester(tmp_path)
    shared = "## Shared\n" + "identical boilerplate paragraph " * 30
    a = _note_meta(tmp_path, "a.md", "title: a", shared)
    b = _note_meta(tmp_path, "b.md", "title: b", shared)
    n_a = ing.process_note(a, force=True)["chunks"]
    n_b = ing.process_note(b, force=True)["chunks"]
    assert n_a >= 1 and n_b == 0
    df = ing.raw_table.search().select(["text_hash"]).limit(None).to_pandas()
    assert df["text_hash"].str.len().eq(40).all()
    assert not df["text_hash"].duplicated().any()


def test_reingest_same_file_is_not_deduped_against_itself(tmp_path):
    ing = _make_ingester(tmp_path)
    fp = _note(tmp_path, "self.md", sections=3)
    first = ing.process_note(fp, force=True)["chunks"]
    second = ing.process_note(fp, force=True)["chunks"]
    assert first == second == ing.raw_table.count_rows()
