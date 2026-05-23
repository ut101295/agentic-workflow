"""Typed memory service.

Three responsibilities:
  - remember(raw_text, ...)       — LLM-classified write (one Gemini call).
  - read(query, history, ...)     — pure-Python keyword recall, no LLM.
  - record_outcome(tool_call, ...) — deterministic tool_outcome write, no LLM.

Persisted to state/memory.json. Loaded lazily, written after every mutation.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from gateway import gateway_chat
from schemas import MemoryClassifyOut, MemoryItem, MemoryKind, ToolCall

STATE_DIR = Path(__file__).parent / "state"
MEMORY_PATH = STATE_DIR / "memory.json"

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at",
    "for", "with", "by", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "i", "me", "my", "we",
    "our", "you", "your", "he", "she", "his", "her", "them", "their",
    "what", "when", "where", "who", "how", "why", "do", "does", "did",
    "can", "could", "should", "would", "will", "shall", "may", "might",
    "have", "has", "had", "from", "as", "if", "than", "then", "so", "not",
    "no", "yes", "also", "about", "into", "out", "up", "down", "over",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


_MEMORY_CLASSIFIER_SYSTEM = """You classify a single piece of text into a typed memory record.

Output JSON matching the provided schema, with these kinds:
  - "fact": a durable observed truth (e.g. "John's office is in HSR Layout").
  - "preference": a user-stated or inferred preference.
  - "tool_outcome": NEVER emit this kind from a free-text input. It is reserved.
  - "scratchpad": a transient note that doesn't fit fact/preference.

For "fact" and "preference":
  - keywords: 3-8 lowercased single words that someone might use to recall this item.
  - descriptor: one short human-readable sentence summarising the item.
  - value: a structured dict capturing the key fields. For dated facts use
    {"entity": "...", "attribute": "...", "value": "YYYY-MM-DD or string"}.

If the input is a generic question ("when is mom's birthday?") with no new fact,
emit kind="scratchpad" with descriptor="" and an empty value. The caller will
discard it. Do NOT invent facts that aren't stated in the input.
"""


class MemoryStore:
    def __init__(self, path: Path = MEMORY_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: list[MemoryItem] = self._load()

    def _load(self) -> list[MemoryItem]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text() or "[]")
        return [MemoryItem.model_validate(r) for r in raw]

    def _save(self) -> None:
        data = [json.loads(it.model_dump_json()) for it in self._items]
        self.path.write_text(json.dumps(data, indent=2))

    @property
    def items(self) -> list[MemoryItem]:
        return list(self._items)

    def remember(self, raw_text: str, *, source: str, run_id: str,
                 goal_id: Optional[str] = None) -> Optional[MemoryItem]:
        """LLM-classify and persist the input. Returns None if classifier
        flags the text as non-storable (empty descriptor)."""
        schema = MemoryClassifyOut.model_json_schema()
        resp = gateway_chat(
            messages=[{"role": "user", "content": raw_text}],
            system=_MEMORY_CLASSIFIER_SYSTEM,
            provider="g",
            auto_route="memory",
            temperature=1.0,
            max_tokens=512,
            response_format={"type": "json_schema", "schema": schema, "name": "memory_classify"},
        )
        parsed = resp.get("parsed") or {}
        try:
            out = MemoryClassifyOut.model_validate(parsed)
        except Exception:
            return None

        if out.kind == "tool_outcome":
            # Reserved kind; classifier shouldn't pick it. Downgrade to scratchpad.
            return None
        if not out.descriptor.strip():
            return None

        item = MemoryItem(
            id=f"mem_{uuid.uuid4().hex[:10]}",
            kind=out.kind,
            keywords=[k.lower() for k in out.keywords if k],
            descriptor=out.descriptor.strip(),
            value=out.value,
            artifact_id=None,
            source=source,
            run_id=run_id,
            goal_id=goal_id,
            confidence=0.85,
            created_at=datetime.utcnow(),
        )
        self._items.append(item)
        self._save()
        return item

    def record_outcome(self, *, tool_call: ToolCall, result_text: str,
                       artifact_id: Optional[str], run_id: str,
                       goal_id: Optional[str]) -> MemoryItem:
        """Deterministic write for an MCP dispatch outcome. No LLM."""
        kw_src = tool_call.name + " " + " ".join(str(v) for v in tool_call.arguments.values())
        keywords = sorted(_tokens(kw_src))[:12]
        descriptor_arg = next(iter(tool_call.arguments.values()), "")
        descriptor = f"{tool_call.name}({descriptor_arg!s:.60}) -> {result_text[:120]}"
        item = MemoryItem(
            id=f"mem_{uuid.uuid4().hex[:10]}",
            kind="tool_outcome",
            keywords=keywords,
            descriptor=descriptor,
            value={"tool": tool_call.name, "arguments": tool_call.arguments,
                   "result_preview": result_text[:300]},
            artifact_id=artifact_id,
            source="action",
            run_id=run_id,
            goal_id=goal_id,
            confidence=1.0,
            created_at=datetime.utcnow(),
        )
        self._items.append(item)
        self._save()
        return item

    def read(self, query: str, history: list[dict], *,
             kinds: Optional[list[MemoryKind]] = None, top_k: int = 8) -> list[MemoryItem]:
        """Keyword-overlap recall. No LLM call."""
        q_tokens = _tokens(query)
        # Also boost on recent history tool names / args (last 3 entries).
        for ev in history[-3:]:
            for v in (ev.get("arguments") or {}).values():
                q_tokens |= _tokens(str(v))

        if not q_tokens:
            # Fall back to most-recent items.
            pool = self._items if not kinds else [i for i in self._items if i.kind in kinds]
            return list(reversed(pool))[:top_k]

        scored: list[tuple[float, int, MemoryItem]] = []
        for idx, it in enumerate(self._items):
            if kinds and it.kind not in kinds:
                continue
            item_tokens = set(it.keywords) | _tokens(it.descriptor)
            overlap = len(q_tokens & item_tokens)
            if overlap == 0 and it.kind != "tool_outcome":
                continue
            # tool_outcome items get a small recency bonus even with zero overlap
            # so the loop can see what just happened.
            recency_bonus = 0.01 * idx
            score = overlap + recency_bonus
            scored.append((score, idx, it))

        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [it for _, _, it in scored[:top_k]]


memory = MemoryStore()
