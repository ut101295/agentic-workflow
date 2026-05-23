"""agent6 — main loop wiring Perception, Memory, Decision, Action.

Invoke:  uv run python agent6.py "<your query>"

Requires:
  - LLM Gateway V3 running on http://localhost:8101 (cd llm_gatewayV3 && ./run.sh)
  - mcp_server.py importable in this directory (launched as a stdio subprocess)
  - .env in this directory with provider keys
"""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import action
import decision
import perception
from artifacts import artifacts
from gateway import gateway_alive
from memory import memory
from schemas import Goal, ToolCall

load_dotenv(Path(__file__).parent / ".env")

MAX_ITERATIONS = 14  # cushion over the 12-iter cap from THEORY.md (twice the largest expected)


def ensure_gateway() -> None:
    if not gateway_alive():
        raise RuntimeError(
            "LLM Gateway V3 is not reachable at http://localhost:8101.\n"
            "Start it with:  cd llm_gatewayV3 && ./run.sh"
        )


def _tools_for_gateway(tools_list) -> list[dict]:
    """Convert MCP tool listing into the gateway's ToolDef shape."""
    out: list[dict] = []
    for t in tools_list:
        out.append({
            "name": t.name,
            "description": (t.description or "")[:600],
            "input_schema": t.inputSchema or {"type": "object", "properties": {}},
        })
    return out


@asynccontextmanager
async def mcp_session():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).parent / "mcp_server.py")],
        env=None,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def load_tools(session: ClientSession) -> list[dict]:
    listing = await session.list_tools()
    return _tools_for_gateway(listing.tools)


def _print_perception(obs_goals: list[Goal]) -> None:
    for g in obs_goals:
        mark = "done" if g.done else "open"
        attach = f"  attach={g.attach_artifact_id}" if g.attach_artifact_id else ""
        print(f"[perception]    [{mark}] {g.text}{attach}")


def _print_action(tool_call: ToolCall, result_text: str) -> None:
    args_repr = json.dumps(tool_call.arguments)
    if len(args_repr) > 140:
        args_repr = args_repr[:137] + "..."
    print(f"[decision]      TOOL_CALL: {tool_call.name}({args_repr})")
    summary = result_text[:200].replace("\n", " ")
    print(f"[action]        -> {summary}")


def final_answer_from(history: list[dict]) -> str:
    """Concatenate per-goal answers in order. Each goal yields its own answer
    event when Decision settles it; the final response is the union, deduplicated."""
    seen: set[str] = set()
    by_goal: dict[str, str] = {}
    order: list[str] = []
    for ev in history:
        if ev.get("kind") != "answer":
            continue
        text = (ev.get("text") or "").strip()
        gid = ev.get("goal_id") or ""
        if not text or text in seen:
            continue
        seen.add(text)
        # Later answers for the same goal override earlier ones.
        if gid in by_goal:
            order.remove(gid)
        by_goal[gid] = text
        order.append(gid)

    if order:
        return "\n\n".join(by_goal[g] for g in order)

    # All goals resolved via tool calls (e.g. create_file batches). Summarise
    # the successful actions — no explicit answer event was produced.
    parts: list[str] = []
    for ev in history:
        if ev.get("kind") != "action":
            continue
        descriptor = str(ev.get("result_descriptor", "")).strip()
        if descriptor.startswith("[error]"):
            continue
        tool = ev.get("tool", "")
        args = ev.get("arguments", {}) or {}
        # Show the most user-meaningful arg first (path/url/query if present).
        for key in ("path", "url", "query"):
            if key in args:
                parts.append(f"- {tool}: {key}={args[key]!s:.80}")
                break
        else:
            parts.append(f"- {tool}: {next(iter(args.values()), '')!s:.80}")
    if parts:
        return "All goals completed via tool actions:\n" + "\n".join(parts)
    return "Agent produced no output."


async def run(query: str) -> str:
    ensure_gateway()
    run_id = uuid.uuid4().hex[:8]
    history: list[dict] = []
    prior_goals: list[Goal] = []

    print(f"\n=== run_id={run_id} ===")
    print(f"query: {query}\n")

    # Durable memory: classify the query so any facts/preferences in it survive.
    try:
        memory.remember(query, source="user_query", run_id=run_id)
    except Exception as e:
        print(f"[memory.remember] skipped: {e!r}")

    async with mcp_session() as session:
        tools = await load_tools(session)

        for it in range(1, MAX_ITERATIONS + 1):
            print(f"\n--- iter {it} ---")

            hits = memory.read(query, history)
            print(f"[memory.read]   {len(hits)} hits")

            obs = perception.observe(query, hits, history, prior_goals, run_id)
            prior_goals = obs.goals
            _print_perception(obs.goals)

            if obs.all_done:
                print("[done] all goals satisfied")
                break

            goal = obs.next_unfinished()
            if goal is None:
                break

            attached: list[tuple[str, bytes]] = []
            if goal.attach_artifact_id and artifacts.exists(goal.attach_artifact_id):
                blob = artifacts.get_bytes(goal.attach_artifact_id)
                attached.append((goal.attach_artifact_id, blob))
                print(f"[attach]        {goal.attach_artifact_id} ({len(blob)} bytes)")

            out = decision.next_step(goal, hits, attached, history, tools)

            if out.is_answer:
                print(f"[decision]      ANSWER: {(out.answer or '')[:300]}")
                history.append({
                    "iter": it, "kind": "answer",
                    "goal_id": goal.id, "text": out.answer,
                })
                continue

            tool_call = out.tool_call
            assert tool_call is not None
            result_text, art_id = await action.execute(session, tool_call)
            _print_action(tool_call, result_text)

            memory.record_outcome(
                tool_call=tool_call,
                result_text=result_text,
                artifact_id=art_id,
                run_id=run_id,
                goal_id=goal.id,
            )
            history.append({
                "iter": it, "kind": "action", "goal_id": goal.id,
                "tool": tool_call.name, "arguments": tool_call.arguments,
                "result_descriptor": result_text[:300],
                "artifact_id": art_id,
            })
        else:
            print(f"[stop] hit MAX_ITERATIONS={MAX_ITERATIONS}")

    answer = final_answer_from(history)
    print("\n=== FINAL ===")
    print(answer)
    return answer


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: uv run python agent6.py \"<your query>\"", file=sys.stderr)
        sys.exit(2)
    query = sys.argv[1]
    asyncio.run(run(query))


if __name__ == "__main__":
    main()
