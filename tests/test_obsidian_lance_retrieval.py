"""Tests for Lance hybrid retrieval (fusion, rerank, dedup)."""

from unittest.mock import MagicMock, patch

import pytest


class _FakeSeries:
    """Minimal Series stand-in for _row_to_metadata tests."""

    def __init__(self, data):
        self._data = data

    @property
    def index(self):
        return self._data.keys()

    def get(self, key, default=None):
        return self._data.get(key, default)


def test_row_to_metadata_maps_source_file():
    from src.obsidian_lance_retrieval import _row_to_metadata

    row = _FakeSeries(
        {
            "text": "hello",
            "source_file": r"C:\vault\notes\foo.md",
            "chunk_index": "2",
            "title": "Foo Note",
        }
    )
    meta = _row_to_metadata(row, "curated")
    assert meta["source"] == r"C:\vault\notes\foo.md"
    assert meta["title"] == "Foo Note"
    assert meta["chunk"] == "2"
    assert meta["trust_level"] == "curated"


def test_retrieve_obsidian_context_merges_and_ranks():
    fake_vector = [0.1] * 384
    embedder = MagicMock()
    embedder.query_embed.return_value = iter([fake_vector])
    embedder.embed.return_value = iter([fake_vector])

    hits_curated = [
        {"text": "curated chunk", "metadata": {"source": "/a.md", "title": "A", "trust_level": "curated"}, "distance": 0.2}
    ]
    hits_raw = [
        {"text": "raw chunk", "metadata": {"source": "/b.md", "title": "B", "trust_level": "raw"}, "distance": 0.5}
    ]

    def fake_search(table, query_vector, limit, trust_level, curated_boost):
        return hits_curated if trust_level == "curated" else hits_raw

    with patch("src.obsidian_lance_retrieval.lancedb.connect", return_value=MagicMock()):
        with patch("src.obsidian_lance_retrieval._get_embedder", return_value=embedder):
            with patch("src.obsidian_lance_retrieval.USE_RERANKER", False):
                with patch("src.obsidian_lance_retrieval.LANCE_DB_PATH") as mock_path:
                    mock_path.exists.return_value = True
                    with patch("src.obsidian_lance_retrieval._search_table", side_effect=fake_search):
                        with patch("src.obsidian_lance_retrieval._search_table_fts", return_value=[]):
                            from src.obsidian_lance_retrieval import retrieve_obsidian_context

                            formatted, metas, docs, distances = retrieve_obsidian_context(
                                "test query", k=2, hybrid=False
                            )

    assert len(docs) == 2
    assert docs[0] == "curated chunk"
    assert metas[0]["trust_level"] == "curated"
    assert "curated chunk" in formatted
    assert len(distances) == 2


def test_reciprocal_rank_fusion_prefers_agreement():
    from src.obsidian_lance_retrieval import reciprocal_rank_fusion

    a = {"text": "shared", "metadata": {"source": "a.md", "chunk": "0"}, "distance": 0.4}
    b = {"text": "only-dense", "metadata": {"source": "b.md", "chunk": "0"}, "distance": 0.1}
    c = {"text": "only-lex", "metadata": {"source": "c.md", "chunk": "0"}, "distance": 0.2}
    fused = reciprocal_rank_fusion([[b, a], [c, a]])
    assert fused[0]["text"] == "shared"


def test_neural_rerank_orders_by_score():
    from src.obsidian_lance_retrieval import _neural_rerank

    hits = [
        {"text": "wrong", "metadata": {"source": "a.md"}, "distance": 0.1},
        {"text": "right", "metadata": {"source": "b.md"}, "distance": 0.9},
    ]
    encoder = MagicMock()
    encoder.rerank.return_value = iter([0.05, 0.91])
    with patch("src.obsidian_lance_retrieval.USE_RERANKER", True):
        with patch("src.obsidian_lance_retrieval._get_reranker", return_value=encoder):
            ranked = _neural_rerank(hits, "test query")
    assert ranked[0]["text"] == "right"
    assert ranked[0]["rerank_score"] == pytest.approx(0.91)


def test_transcript_table_searched_only_when_requested(monkeypatch):
    import src.obsidian_lance_retrieval as R
    from scripts.rag_routing import TRANSCRIPT_COLLECTION

    opened = []
    db = MagicMock()
    db.open_table.side_effect = lambda name: opened.append(name) or MagicMock(name=name)
    monkeypatch.setattr(R, "_search_table", lambda *a, **k: [])
    R._collect_dense_hits(db, [0.0], per_table_limit=3, curated_boost=0.85)
    assert TRANSCRIPT_COLLECTION not in opened
    opened.clear()
    R._collect_dense_hits(db, [0.0], per_table_limit=3, curated_boost=0.85, include_transcripts=True)
    assert TRANSCRIPT_COLLECTION in opened


def test_collapse_duplicate_texts_keeps_best():
    from src.obsidian_lance_retrieval import _collapse_duplicate_texts

    hits = [
        {"text": "Same  Text", "distance": 0.2, "metadata": {"source": "a"}},
        {"text": "same text", "distance": 0.1, "metadata": {"source": "b"}},
        {"text": "other", "distance": 0.3, "metadata": {"source": "c"}},
    ]
    out = _collapse_duplicate_texts(hits)
    assert [h["metadata"]["source"] for h in out] == ["b", "c"]


def test_neural_rerank_truncates_passages_to_512_chars(monkeypatch):
    import src.obsidian_lance_retrieval as R

    seen = {}

    class _Enc:
        def rerank(self, q, docs):
            seen["docs"] = list(docs)
            return [float(i) for i in range(len(docs))]

    monkeypatch.setattr(R, "USE_RERANKER", True)
    monkeypatch.setattr(R, "_get_reranker", lambda: _Enc())
    hits = [{"text": "x" * 2000, "metadata": {}, "distance": 0.1}, {"text": "short", "metadata": {}, "distance": 0.2}]
    out = R._neural_rerank(hits, "q")
    assert [len(d) for d in seen["docs"]] == [R.RERANK_MAX_CHARS, 5] and R.RERANK_MAX_CHARS == 512
    assert len(out[1]["text"]) == 2000, "caller still gets the full passage"


def test_rerank_pool_is_12(monkeypatch, tmp_path):
    import src.obsidian_lance_retrieval as R

    monkeypatch.setattr(R, "LANCE_DB_PATH", tmp_path)

    hits = [{"text": f"doc {i}", "metadata": {"source": str(i)}, "distance": i / 100} for i in range(40)]
    sizes = []
    monkeypatch.setattr(R, "_get_embedder", lambda: object())
    monkeypatch.setattr(R, "_query_vector", lambda e, q: [0.0])
    monkeypatch.setattr(R.lancedb, "connect", lambda p: object())
    monkeypatch.setattr(R, "_collect_dense_hits", lambda *a, **k: list(hits))
    monkeypatch.setattr(R, "_collect_fts_hits", lambda *a, **k: [])
    monkeypatch.setattr(R, "_neural_rerank", lambda pool, q: sizes.append(len(pool)) or pool)
    R.retrieve_obsidian_context("q", k=3)
    R.retrieve_obsidian_context("q", k=3, hybrid=False)
    assert sizes == [12, 12]
