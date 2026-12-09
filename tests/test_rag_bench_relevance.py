"""Pure scoring for the labelled relevance set (no DB needed)."""

from __future__ import annotations


def test_relevance_grade_and_ndcg3_pure():
    """Labelled relevance (informational): file substring + optional text substring, graded 1-2."""
    from scripts.rag_bench import grade_hit, ndcg3

    labels = [
        {"file": "NETWORK-MAP", "text": "409", "grade": 2},
        {"file": "extension_error", "grade": 1},
    ]
    assert grade_hit("C:/x/NETWORK-MAP.md", "No local bots (409 conflict)", labels) == 2
    assert grade_hit("C:/x/NETWORK-MAP.md", "unrelated chunk", labels) == 0
    assert grade_hit("cursor_extension_error.md", "anything", labels) == 1
    assert ndcg3([2, 1, 0], labels) == 1.0
    assert ndcg3([0, 0, 0], labels) == 0.0
    assert 0.0 < ndcg3([0, 1, 2], labels) < 1.0
    assert ndcg3([1, 0, 0], []) is None  # unlabelled query is excluded, not scored 0
