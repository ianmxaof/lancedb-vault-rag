#!/usr/bin/env python3
"""Second Brain RAG bench — committed, re-runnable gate source.

Measures the Obsidian LanceDB retrieval stack over a fixed query set and
prints one JSON document. ``tests/test_rag_bench_gates.py`` turns that JSON
into pass/fail gates.

  py scripts/rag_bench.py                      # print JSON
  py scripts/rag_bench.py --out docs/bench/x.json
  py scripts/rag_bench.py --stats-only         # tables/fragments/indices only (fast)

Transcript rule (one rule, recorded in the JSON as ``transcript_rule``):
a hit counts as transcript when metadata ``source`` starts with
``cursor-agent-transcript`` (covers the ``-transcripts`` spelling) OR
metadata ``type == 'dev-chat'``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

def _load_queries() -> List[str]:
    """Bench queries: one per line in the file named by RAG_BENCH_QUERIES, else generic defaults."""
    path = os.getenv("RAG_BENCH_QUERIES")
    if path and Path(path).is_file():
        return [q.strip() for q in Path(path).read_text(encoding="utf-8").splitlines() if q.strip()]
    return [
        "how does the deploy script work",
        "cause of the 409 conflict error",
        "image overlay pipeline",
        "pricing decisions for products",
        "worker restart flakiness",
        "model routing and fallback",
        "research queue prefilter",
        "vault chunking strategy",
    ]


GATE_QUERIES: List[str] = _load_queries()

from scripts.rag_routing import TRANSCRIPT_RULE, is_transcript  # noqa: E402  (single shared rule)

# Falsifiable gate thresholds (mirrored in tests/test_rag_bench_gates.py).
GATES = {
    "vector_ms_median_lt": 100.0,
    "keyword_hit_queries_eq": len(GATE_QUERIES),
    "total_ms_median_lt": 1500.0,
    "transcript_share_top3_lt": 0.30,
    "fragments_per_table_lt": 10,
}


RELEVANCE_LABELS_PATH = Path(__file__).resolve().parent.parent / "docs" / "bench" / "relevance_labels.json"


def load_relevance_labels(path: Path = RELEVANCE_LABELS_PATH) -> Dict[str, List[Dict[str, Any]]]:
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")).get("labels") or {})
    except (OSError, ValueError):
        return {}


def grade_hit(source_file: str, text: str, labels: List[Dict[str, Any]]) -> int:
    """Best label grade matching this hit (file substring + optional text substring), else 0."""
    best = 0
    low = (text or "").lower()
    for lab in labels:
        if lab.get("file") and lab["file"] in (source_file or ""):
            needle = str(lab.get("text") or "").lower()
            if not needle or needle in low:
                best = max(best, int(lab.get("grade") or 0))
    return best


def ndcg3(grades: List[int], labels: List[Dict[str, Any]]) -> Optional[float]:
    """nDCG@3 of the top-3 grades; None when the query has no labels (excluded from the mean)."""
    import math

    ideal_grades = sorted((int(l.get("grade") or 0) for l in labels), reverse=True)[:3]
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_grades))
    if ideal <= 0:
        return None
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(grades[:3]))
    return round(min(1.0, dcg / ideal), 3)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _table_names(db) -> List[str]:
    listed = db.list_tables()
    names = list(getattr(listed, "tables", None) or [])
    if not names and hasattr(db, "table_names"):
        names = list(db.table_names())
    return [n for n in names if isinstance(n, str)]


def table_stats(db) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for name in sorted(_table_names(db)):
        tb = db.open_table(name)
        row: Dict[str, Any] = {"rows": tb.count_rows(), "version": tb.version}
        try:
            idx = tb.list_indices()
            row["indices"] = [
                {"name": getattr(i, "name", str(i)), "type": str(getattr(i, "index_type", "")),
                 "columns": list(getattr(i, "columns", []) or [])}
                for i in idx
            ]
        except Exception as exc:  # noqa: BLE001
            row["indices"] = f"error: {exc}"
        try:
            st = tb.stats()
            st = st if isinstance(st, dict) else dict(st)
            frag = st.get("fragment_stats") or {}
            frag = frag if isinstance(frag, dict) else dict(frag)
            row["fragments"] = int(frag.get("num_fragments", -1))
            row["small_fragments"] = int(frag.get("num_small_fragments", -1))
            row["total_bytes"] = int(st.get("total_bytes", -1))
        except Exception as exc:  # noqa: BLE001
            row["fragments"] = -1
            row["stats_error"] = str(exc)
        idx_list = row["indices"] if isinstance(row["indices"], list) else []
        row["has_fts_text"] = any(
            "text" in i["columns"] and "fts" in (i["type"] + i["name"]).lower()
            or ("text" in i["columns"] and "inverted" in i["type"].lower())
            for i in idx_list
        )
        out[name] = row
    return out


def run_bench(*, stats_only: bool = False, queries: List[str] | None = None) -> Dict[str, Any]:
    import lancedb

    from scripts.config import LANCE_DB_PATH, RERANKER_MODEL
    import src.obsidian_lance_retrieval as R

    queries = list(queries or GATE_QUERIES)
    result: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lance_db_path": str(LANCE_DB_PATH),
        "transcript_rule": TRANSCRIPT_RULE,
        "gates": GATES,
    }
    db = lancedb.connect(str(LANCE_DB_PATH))
    result["tables"] = table_stats(db)
    if stats_only:
        return result

    t0 = time.perf_counter()
    embedder = R._get_embedder()
    result["embedder_load_ms"] = _ms(t0)
    t0 = time.perf_counter()
    try:
        R._get_reranker()
        result["reranker_load_ms"] = _ms(t0)
        result["reranker_model"] = RERANKER_MODEL
    except Exception as exc:  # noqa: BLE001
        result["reranker_error"] = str(exc)

    per_query: List[Dict[str, Any]] = []
    rel_labels = load_relevance_labels()
    # Pass 0 = cold (first total query is reported separately), pass 1 = warm.
    cold_total_ms = None
    for pass_no in (0, 1):
        for q in queries:
            row: Dict[str, Any] = {"q": q}
            t0 = time.perf_counter()
            vec = R._query_vector(embedder, q)
            row["embed_ms"] = _ms(t0)
            t0 = time.perf_counter()
            dense = R._collect_dense_hits(db, vec, per_table_limit=12, curated_boost=0.85)
            row["vector_ms"] = _ms(t0)
            row["vector_hits"] = len(dense)
            t0 = time.perf_counter()
            fts = R._collect_fts_hits(db, q, per_table_limit=12, curated_boost=0.85)
            row["keyword_ms"] = _ms(t0)
            row["keyword_hits"] = len(fts)
            t0 = time.perf_counter()
            _ctx, meta, docs, _dist = R.retrieve_obsidian_context(q, k=3, hybrid=True)
            row["total_ms"] = _ms(t0)
            if cold_total_ms is None:
                cold_total_ms = row["total_ms"]
            row["top3"] = [
                {
                    "title": str(m.get("title") or "")[:60],
                    "source": str(m.get("source") or "")[:60],
                    "transcript": is_transcript(m),
                }
                for m in meta
            ]
            q_labels = rel_labels.get(q) or []
            row["relevance_grades"] = [
                grade_hit(str(m.get("source_file") or m.get("source") or ""), str(d or ""), q_labels)
                for m, d in zip(meta, docs)
            ]
            row["ndcg3"] = ndcg3(row["relevance_grades"], q_labels)
            if pass_no == 1:
                per_query.append(row)

    def med(key: str) -> float:
        return round(statistics.median(r[key] for r in per_query), 1)

    top3_all = [h for r in per_query for h in r["top3"]]
    result["queries"] = per_query
    result["summary"] = {
        "cold_first_total_ms": cold_total_ms,
        "embed_ms_median": med("embed_ms"),
        "vector_ms_median": med("vector_ms"),
        "keyword_ms_median": med("keyword_ms"),
        "total_ms_median": med("total_ms"),
        "total_ms_max": round(max(r["total_ms"] for r in per_query), 1),
        "keyword_hit_queries": sum(1 for r in per_query if r["keyword_hits"] > 0),
        "transcript_share_top3": round(
            sum(1 for h in top3_all if h["transcript"]) / max(1, len(top3_all)), 3
        ),
        "relevance_ndcg3_mean": (
            round(statistics.mean(scored), 3)
            if (scored := [r["ndcg3"] for r in per_query if r.get("ndcg3") is not None])
            else None
        ),
        "relevance_labelled_queries": len(scored),
        "rerank_config": {"max_chars": R.RERANK_MAX_CHARS, "pool": R.RERANK_POOL},
        "query_count": len(per_query),
    }
    return result


def evaluate_gates(result: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return {gate: {pass, value, threshold}} for the five bench-measurable gates."""
    s = result.get("summary") or {}
    tables = result.get("tables") or {}
    obs = {k: v for k, v in tables.items() if k.startswith("obsidian_")}
    max_frag = max((int(v.get("fragments", 10**9)) for v in obs.values()), default=10**9)
    fts_ok = bool(obs) and all(v.get("has_fts_text") for v in obs.values())
    return {
        "vector_ms": {"value": s.get("vector_ms_median"), "threshold": f"< {GATES['vector_ms_median_lt']}",
                      "pass": s.get("vector_ms_median", 1e9) < GATES["vector_ms_median_lt"]},
        "keyword_hits": {"value": s.get("keyword_hit_queries"), "fts_index_all_tables": fts_ok,
                         "threshold": f"== {GATES['keyword_hit_queries_eq']} and FTS index present",
                         "pass": fts_ok and s.get("keyword_hit_queries") == GATES["keyword_hit_queries_eq"]},
        "total_ms": {"value": s.get("total_ms_median"), "threshold": f"< {GATES['total_ms_median_lt']}",
                     "pass": s.get("total_ms_median", 1e9) < GATES["total_ms_median_lt"]},
        "transcript_share": {"value": s.get("transcript_share_top3"),
                             "threshold": f"< {GATES['transcript_share_top3_lt']}",
                             "pass": s.get("transcript_share_top3", 1.0) < GATES["transcript_share_top3_lt"]},
        "fragments": {"value": {k: v.get("fragments") for k, v in obs.items()},
                      "threshold": f"< {GATES['fragments_per_table_lt']} per table",
                      "pass": max_frag < GATES["fragments_per_table_lt"]},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Second Brain RAG bench (JSON)")
    ap.add_argument("--out", type=Path, help="Also write JSON to this path")
    ap.add_argument("--stats-only", action="store_true", help="Table stats only (no models)")
    args = ap.parse_args()
    result = run_bench(stats_only=args.stats_only)
    if not args.stats_only:
        result["gate_eval"] = evaluate_gates(result)
    text = json.dumps(result, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
