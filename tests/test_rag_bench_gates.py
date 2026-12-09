"""Falsifiable Second Brain RAG gates over the live LanceDB.

Runs scripts/rag_bench.py once per session (~1-2 min: models + 16 queries).
Skipped when the live DB is absent or RAG_BENCH_SKIP=1, so the normal suite
does not depend on local data.

Gates still waiting on their fix slice are xfail(strict=True): an
unexpected pass FAILS the run, forcing the marker to be removed in the
slice that lands the fix. Never convert these to plain skips.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts.config import LANCE_DB_PATH

pytestmark = [
    pytest.mark.skipif(
        os.getenv("RAG_BENCH_SKIP") == "1" or not Path(LANCE_DB_PATH).exists(),
        reason="live LanceDB missing or RAG_BENCH_SKIP=1",
    ),
]

_ROOT = Path(__file__).resolve().parent.parent
INGEST_PROBE = _ROOT / "docs" / "bench" / "ingest_probe_latest.json"


def _pending(slice_name: str):
    return pytest.mark.xfail(strict=True, reason=f"pending fix slice {slice_name}")


@pytest.fixture(scope="module")
def bench():
    from scripts.rag_bench import evaluate_gates, run_bench

    result = run_bench()
    return result, evaluate_gates(result)


def test_bench_shape(bench):
    result, gates = bench
    assert result["summary"]["query_count"] == 8
    assert set(gates) == {"vector_ms", "keyword_hits", "total_ms", "transcript_share", "fragments"}


def test_gate_vector_search_under_100ms(bench):
    _, g = bench
    assert g["vector_ms"]["pass"], g["vector_ms"]



def test_gate_keyword_hits_all_queries_and_fts_index_present(bench):
    """Silent-fail guard: 0 keyword hits or a missing FTS index must fail loudly."""
    _, g = bench
    assert g["keyword_hits"]["fts_index_all_tables"], "FTS index missing on an obsidian_* table"
    assert g["keyword_hits"]["pass"], g["keyword_hits"]


def test_gate_total_median_under_1500ms(bench):
    _, g = bench
    assert g["total_ms"]["pass"], g["total_ms"]


def test_gate_transcript_share_top3_under_30pct(bench):
    _, g = bench
    assert g["transcript_share"]["pass"], g["transcript_share"]


def test_gate_fragments_per_table_under_10(bench):
    _, g = bench
    assert g["fragments"]["pass"], g["fragments"]


def test_gate_fragments_flat_after_extra_ingest():
    """Evidence file written by scripts/rag_bench_ingest_probe.py after a real ingest run."""
    assert INGEST_PROBE.exists(), f"missing {INGEST_PROBE}"
    probe = json.loads(INGEST_PROBE.read_text(encoding="utf-8"))
    for table, row in probe["tables"].items():
        assert row["after"] <= row["before"], (table, row)
