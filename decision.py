"""Decision — picks the next action for ONE bounded goal.

Returns either an answer (plain text) or a single ToolCall. Never both.

Routing strategy:
  - When attached artifacts exist: pin to provider="g" (Gemini). Attached
    artifacts blow past the gateway's 8000-token HUGE ceiling, so the router
    can't serve them; Gemini's 1M-context worker is the only viable target.
  - When the goal is a synthesis-class goal (keywords match) WITHOUT attached
    bytes: override to provider="gr" (Groq gpt-oss-120b, reasoning="medium",
    temperature=0). Stronger reasoning for compare/select goals.
  - Otherwise: auto_route="decision" — let the router pool pick TINY/LARGE.
"""
from __future__ import annotations

import json
from typing import Optional

from gateway import gateway_chat
from perception import SYNTHESIS_KEYWORDS
from schemas import DecisionOutput, Goal, MemoryItem, ToolCall

_SYSTEM = """You are the Decision layer of an agent. You see exactly one goal
at a time. You return exactly one of:

  (a) a final ANSWER in plain text that satisfies the current goal, OR
  (b) a single TOOL CALL by invoking one of the provided MCP tools.

Never do both. Never narrate. Never call more than one tool per turn.

Rules:

1. Strings beginning with "art:" are internal artifact handles. They are NOT
   file paths or URLs. NEVER pass them to read_file, fetch_url, or any tool.
   When a goal needs the bytes of an artifact, those bytes appear directly in
   your prompt under "ATTACHED ARTIFACTS". Read them there.

2. When the goal asks for an extraction, a list, a comparison, a selection, or
   a synthesis, your ANSWER must be substantive — at least three sentences or
   an explicit list of items. Do NOT return a meta-answer like "the page is
   ready, how should I proceed?". Do the work the goal requires.

3. If the goal is already satisfied by the history, return a concise ANSWER
   stating the result. Do not re-fetch what has already been fetched.

4. NEVER repeat a tool call that already appears in RECENT HISTORY with the same
   arguments. The result is in memory; either answer from it or fetch a DIFFERENT
   URL/query. Repeating yourself wastes iterations.

5. Choose the smallest tool that moves the goal forward. Prefer answering when
   you already have enough information.
"""


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(none)"
    out: list[str] = []
    for ev in history[-6:]:
        kind = ev.get("kind")
        if kind == "action":
            out.append(
                f"  - iter {ev.get('iter')} action {ev.get('tool')} "
                f"args={json.dumps(ev.get('arguments', {}))[:140]} "
                f"-> {str(ev.get('result_descriptor', ''))[:200]}"
            )
        elif kind == "answer":
            out.append(f"  - iter {ev.get('iter')} answer: {str(ev.get('text', ''))[:200]}")
    return "\n".join(out)


def _format_hits(hits: list[MemoryItem]) -> str:
    if not hits:
        return "(none)"
    return "\n".join(f"  - ({h.kind}) {h.descriptor}" for h in hits[:6])


def _truncate_attached(blob: bytes, limit: int = 80_000) -> str:
    """Attached artifacts are inlined into the prompt. Cap to keep context size sane.
    80K chars ≈ 20K tokens — well within Gemini's free-tier comfort window even when
    multiple artifacts are attached (e.g. Query D fetches 3 pages)."""
    try:
        text = blob.decode("utf-8", errors="replace")
    except Exception:
        text = repr(blob[:limit])
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n\n... [truncated {len(text) - limit} chars] ...\n\n{tail}"


def _format_attached(attached: list[tuple[str, bytes]]) -> str:
    if not attached:
        return "(none)"
    chunks: list[str] = []
    for art_id, blob in attached:
        chunks.append(
            f"--- {art_id} ({len(blob)} bytes) ---\n{_truncate_attached(blob)}"
        )
    return "\n\n".join(chunks)


def _is_synthesis_text(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in SYNTHESIS_KEYWORDS)


def next_step(goal: Goal, hits: list[MemoryItem],
              attached: list[tuple[str, bytes]], history: list[dict],
              mcp_tools: list[dict]) -> DecisionOutput:
    user_msg = (
        f"CURRENT GOAL:\n  {goal.text}\n\n"
        f"MEMORY HITS:\n{_format_hits(hits)}\n\n"
        f"RECENT HISTORY:\n{_format_history(history)}\n\n"
        f"ATTACHED ARTIFACTS:\n{_format_attached(attached)}\n\n"
        f"Decide now. Either call exactly one tool OR return a final answer."
    )

    kwargs: dict = {
        "messages": [{"role": "user", "content": user_msg}],
        "system": _SYSTEM,
        "tools": mcp_tools,
        "tool_choice": "auto",
        "max_tokens": 2048,
    }
    if attached:
        # Long-context path: router can't serve HUGE (>8K tokens). Pin Gemini.
        kwargs["provider"] = "g"
        kwargs["temperature"] = 1.0   # Gemini 3.x loops at low temp
    elif _is_synthesis_text(goal.text):
        # Reasoning-heavy goal with no inlined bytes: prefer Groq's gpt-oss-120b.
        kwargs["provider"] = "gr"
        kwargs["reasoning"] = "medium"
        kwargs["temperature"] = 0.0
    else:
        kwargs["auto_route"] = "decision"
        kwargs["temperature"] = 0.7

    resp = gateway_chat(**kwargs)

    tool_calls = resp.get("tool_calls") or []
    if tool_calls:
        tc_raw = tool_calls[0]
        try:
            tc = ToolCall(
                name=tc_raw["name"],
                arguments=tc_raw.get("arguments", {}) or {},
                id=tc_raw.get("id"),
            )
            return DecisionOutput(answer=None, tool_call=tc)
        except Exception:
            pass

    text = (resp.get("text") or "").strip()
    if not text:
        text = "[decision returned no actionable output]"
    return DecisionOutput(answer=text, tool_call=None)
