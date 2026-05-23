"""Perception — the orchestrator.

One LLM call per iteration, pinned to Gemini via provider="g" at temperature=1.0
(Gemini 3.x loops at low temp on schema-constrained calls; TINY-tier workers are
too small to follow the multi-step procedure reliably).

Three safety nets in Python (NOT in the prompt):
  - positional goal identity: prior Goal.ids stay attached to the same list
    positions; the model never emits ids.
  - sticky-done: a goal that was done last iteration stays done this iteration.
  - force-attach: synthesis-flavoured goals auto-attach the most recent artifact
    when the model didn't pick one.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Optional

from gateway import gateway_chat
from schemas import (
    Goal,
    MemoryItem,
    Observation,
    PerceptionLLMOut,
)

SYNTHESIS_KEYWORDS = {
    "synthesise", "synthesize", "extract", "list", "compare", "decide",
    "choose", "select", "summari", "tell me", "give me", "consolidat",
}

_SYSTEM = """You are the Perception layer of an agent. Your job is to decompose
the user's query into a list of bounded goals and, on each iteration, mark which
goals are already satisfied by the action history.

Output JSON matching the provided schema. Rules:

1. On the FIRST call (when prior goals is empty), decompose the query into 1-4
   short imperative goals. Each goal must be independently checkable.
2. On LATER calls, preserve the goal list shape — same order, same count, same
   wording. Only update the "done" flag on each goal based on the history.
3. Mark goal[i].done = true the moment the history contains an ACTION or ANSWER
   event for that goal_id whose content materially satisfies the goal. A
   substantive ANSWER event (>2 sentences or an explicit list) for a goal IS
   sufficient evidence — mark it done. A "done" goal stays done forever.
4. For the FIRST unfinished goal in the list, if completing it requires the raw
   bytes of a previously fetched artifact, set artifact_index to the integer
   index "i" shown in MEMORY HITS next to the relevant artifact-bearing item.
   Leave artifact_index null for all other goals.
5. Goals are identified by POSITION in the output list. Do not invent goal ids.
   Do not reorder. Do not insert in the middle. Do not drop.
6. If the user's query has only one logical step, emit exactly one goal.
"""


def _format_hits(hits: list[MemoryItem]) -> tuple[str, list[Optional[str]]]:
    """Renders memory hits. Returns the prompt block + a list mapping
    artifact_index -> art:... handle (None for non-artifact rows)."""
    lines: list[str] = []
    index_to_handle: list[Optional[str]] = []
    for i, h in enumerate(hits):
        marker = f"[i={i}]" if h.artifact_id else "    "
        art = f" art={h.artifact_id}" if h.artifact_id else ""
        lines.append(f"{marker} ({h.kind}) {h.descriptor}{art}")
        index_to_handle.append(h.artifact_id)
    if not lines:
        lines.append("(none)")
    return "\n".join(lines), index_to_handle


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(none)"
    out: list[str] = []
    for ev in history[-8:]:
        kind = ev.get("kind")
        if kind == "action":
            out.append(
                f"iter {ev.get('iter')}: action goal={ev.get('goal_id')} "
                f"tool={ev.get('tool')} args={json.dumps(ev.get('arguments', {}))[:140]} "
                f"-> {str(ev.get('result_descriptor', ''))[:160]}"
            )
        elif kind == "answer":
            out.append(
                f"iter {ev.get('iter')}: ANSWER goal={ev.get('goal_id')} "
                f"text={str(ev.get('text', ''))[:600]}"
            )
    return "\n".join(out)


def _format_prior_goals(prior_goals: list[Goal]) -> str:
    if not prior_goals:
        return "(none — this is the first iteration, decompose the query)"
    return "\n".join(
        f"  {i}: [{'done' if g.done else 'open'}] {g.text}"
        for i, g in enumerate(prior_goals)
    )


def _is_synthesis_text(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in SYNTHESIS_KEYWORDS)


def observe(query: str, hits: list[MemoryItem], history: list[dict],
            prior_goals: list[Goal], run_id: str) -> Observation:
    hits_block, index_to_handle = _format_hits(hits)
    user_msg = (
        f"USER QUERY:\n{query}\n\n"
        f"MEMORY HITS (entries marked [i=N] carry an artifact you can attach):\n"
        f"{hits_block}\n\n"
        f"HISTORY (recent actions and answers):\n{_format_history(history)}\n\n"
        f"PRIOR GOALS (preserve order and wording; update done flags):\n"
        f"{_format_prior_goals(prior_goals)}\n\n"
        f"Emit the updated goal list now."
    )

    schema = PerceptionLLMOut.model_json_schema()
    resp = gateway_chat(
        messages=[{"role": "user", "content": user_msg}],
        system=_SYSTEM,
        provider="g",
        auto_route="perception",
        temperature=1.0,
        max_tokens=1024,
        response_format={"type": "json_schema", "schema": schema, "name": "perception_out"},
    )
    parsed = resp.get("parsed") or {}
    try:
        out = PerceptionLLMOut.model_validate(parsed)
    except Exception:
        # Fallback: keep prior goals as-is; nothing changes this iteration.
        return Observation(goals=list(prior_goals))

    # Position-based identity mapping. Reuse prior ids where possible; mint new
    # ids for newly-appended goals.
    first_iteration = not prior_goals
    new_goals: list[Goal] = []
    for i, pg in enumerate(out.goals):
        prior = prior_goals[i] if i < len(prior_goals) else None
        gid = prior.id if prior else f"g_{uuid.uuid4().hex[:6]}"
        text = prior.text if prior else pg.text.strip()

        # Sticky-done — but never mark a goal done on the very first iteration.
        # Decision has not run yet; memory hits alone are not satisfaction.
        if first_iteration:
            done = False
        elif prior and prior.done:
            done = True
        else:
            done = bool(pg.done)

        # Map artifact_index -> handle.
        attach: Optional[str] = None
        if pg.artifact_index is not None and 0 <= pg.artifact_index < len(index_to_handle):
            attach = index_to_handle[pg.artifact_index]
        new_goals.append(Goal(id=gid, text=text, done=done, attach_artifact_id=attach))

    # If the LLM dropped goals, restore them from prior (sticky shape).
    if prior_goals and len(new_goals) < len(prior_goals):
        for i in range(len(new_goals), len(prior_goals)):
            new_goals.append(prior_goals[i])

    # Force-attach safety net: first unfinished synthesis-flavoured goal with
    # no attachment + at least one artifact in hits => attach the most recent.
    first_open = next((g for g in new_goals if not g.done), None)
    if first_open and not first_open.attach_artifact_id and _is_synthesis_text(first_open.text):
        recent_art = None
        for handle in reversed(index_to_handle):
            if handle is not None:
                recent_art = handle
                break
        if recent_art:
            first_open.attach_artifact_id = recent_art

    return Observation(goals=new_goals)
