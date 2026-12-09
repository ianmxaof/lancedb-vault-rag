#!/usr/bin/env python3
"""Gate-6 evidence: fragment count stays flat across one real ingest run.

Runs scripts/obsidian_bulk_ingest.py the way a scheduled sync job does
(--memory-safe), forcing a few files so the run actually writes, and records
fragments per table before/after into docs/bench/ingest_probe_latest.json.

  py scripts/rag_bench_ingest_probe.py                     # default: 3 inbox files
  py scripts/rag_bench_ingest_probe.py --paths 0-Inbox --limit 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

OUT = _ROOT / "docs" / "bench" / "ingest_probe_latest.json"


def _frag_snapshot() -> dict:
    import lancedb

    from scripts.config import LANCE_DB_PATH
    from scripts.rag_bench import table_stats

    stats = table_stats(lancedb.connect(str(LANCE_DB_PATH)))
    return {k: {"fragments": v.get("fragments"), "rows": v.get("rows")} for k, v in stats.items()
            if k.startswith("obsidian_")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="*", default=[str(_ROOT / "knowledge" / "inbox")])
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    before = _frag_snapshot()
    cmd = [sys.executable, str(_ROOT / "scripts" / "obsidian_bulk_ingest.py"),
           "--paths", *args.paths, "--memory-safe", "--force-all", "--limit", str(args.limit)]
    proc = subprocess.run(cmd, cwd=str(_ROOT), capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    done = [ln for ln in proc.stderr.splitlines() + proc.stdout.splitlines()
            if "Done:" in ln or "Post-ingest" in ln]
    after = _frag_snapshot()
    report = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cmd": " ".join(cmd[1:]),
        "returncode": proc.returncode,
        "log": done,
        "tables": {k: {"before": before[k]["fragments"], "after": after.get(k, {}).get("fragments"),
                       "rows_before": before[k]["rows"], "rows_after": after.get(k, {}).get("rows")}
                   for k in before},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
