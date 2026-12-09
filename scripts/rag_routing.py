"""Shared routing + dedup rules for the Obsidian Lance tables.

One transcript rule, used by the ingester, the migration, retrieval and the
bench, so "what is a transcript" can't drift between them.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping

TRANSCRIPT_COLLECTION = "obsidian_transcripts"
TRANSCRIPT_RULE = "source startswith 'cursor-agent-transcript' OR type == 'dev-chat'"

_WS = re.compile(r"\s+")


def is_transcript(meta: Mapping[str, Any]) -> bool:
    source = str(meta.get("source") or "").strip().lower()
    kind = str(meta.get("type") or "").strip().lower()
    return source.startswith("cursor-agent-transcript") or kind == "dev-chat"


def text_hash(text: str) -> str:
    """Whitespace/case-normalized sha1 of chunk text (exact-duplicate key)."""
    norm = _WS.sub(" ", (text or "").strip().lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()
