# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A from-scratch agentic workflow assignment (EAGV3 Session 6). The agent runs four cognitive layers — **Perception → Memory → Decision → Action** — in a loop, calling tools through an MCP server and LLMs through a local FastAPI gateway. See [_internal/ASSIGNMENT.md](_internal/ASSIGNMENT.md) for the spec and target queries; the four queries are the assignment, not toys.

## Hard constraints (from the assignment)

These are non-negotiable — don't refactor them away:

- **No third-party agentic frameworks.** No LangGraph, LangChain, CrewAI. The architecture and contracts *are* the assignment.
- **Pydantic v2 on every layer boundary.** No free-form dicts passing between perception/memory/decision/action. No regex on LLM output — use `response_format` with a JSON schema via the gateway.
- **Every LLM call goes through `llm_gatewayV3`.** No direct `openai`/`google-generativeai`/etc. imports in agent code. If the gateway is running on port 8101 and `.env` has keys, the agent uses it. See [llm_gatewayV3/README.md](llm_gatewayV3/README.md) for the `auto_route` cognitive-layer hints (`perception` | `memory` | `decision`).
- **MCP stdio transport** for all tool calls. Don't reimplement tool dispatch — use the MCP session.
- **`state/` must be cleanable between attempts** and is gitignored. Query C of the four target queries specifically tests durable cross-run memory: run 1 records a fact, run 2 reads it.
- **`uv` for dependency management.** No manual venv activation in instructions.

## Architecture

### The agent loop ([agent6.py](agent6.py))

One iteration:

1. `memory.remember(query, ...)` — classify the user query; persist any facts/preferences so they survive into future runs.
2. `memory.read(query, history)` → hits — retrieve relevant prior context.
3. `perception.observe(query, hits, history, prior_goals, run_id)` → `Observation` with a list of `Goal`s and an `all_done` flag.
4. If `all_done`, break. Otherwise pick `obs.next_unfinished()` goal.
5. If the goal references an artifact, attach its bytes from `artifacts`.
6. `decision.next_step(goal, hits, attached, history, tools)` → either an answer or a `ToolCall`.
7. If it's a tool call: `action.execute(session, tool_call)` → `(result_text, artifact_id)`, then `memory.record_outcome(...)` and append to `history`.
8. Loop, capped at `MAX_ITERATIONS`. Queries that exceed 2× the documented expected iteration count are considered failing.

The four cognitive layers must be separate modules (`memory.py`, `perception.py`, `decision.py`, `action.py`) with typed Pydantic contracts on their inputs and outputs. The wiring lives in [agent6.py](agent6.py).

### The MCP server ([mcp_server.py](mcp_server.py))

FastMCP server, stdio transport. Nine tools sandboxed under `./sandbox/`:

- `web_search` — Tavily primary (capped at 5 results, soft cap 950/1000 monthly logged to `usage.json`), DuckDuckGo fallback.
- `fetch_url` — crawl4ai headless Chromium → clean markdown. **Note:** crawl4ai's Rich-based stdout would corrupt the MCP JSON-RPC stream, so the server `dup2`'s fd 1 → fd 2 around the call. Don't remove that.
- `get_time`, `currency_convert` (frankfurter.dev).
- `read_file`, `list_dir`, `create_file`, `update_file`, `edit_file` — all sandboxed via `_safe()` which rejects path escape.

Run standalone: `python mcp_server.py`. The agent launches it as a subprocess over stdio.

### The LLM gateway ([llm_gatewayV3/](llm_gatewayV3/))

FastAPI service on port **8101**. V3 = V2 + a router pool that classifies incoming work into TINY (<1K tokens) / LARGE (1K–8K) / HUGE (>8K, returns 503) and picks a worker tier accordingly.

Key idea — the **separation-of-concerns wall** ([llm_gatewayV3/main.py](llm_gatewayV3/main.py) `_classify_tier()`): the router LLM only ever sees `{token_count, ~800-char sample}`. It never sees the worker's system prompt, tools, schema, or history. Don't break this wall when extending the gateway.

Seven worker providers (Ollama / Gemini / NVIDIA NIM / Groq / Cerebras / OpenRouter / GitHub Models) and four router providers. Failover orders are env-configurable via `LLM_ORDER` and `ROUTER_ORDER`.

Wire-compatible with V2 — calls without `auto_route` behave identically to V2. Use `auto_route="perception"|"memory"|"decision"` on the cognitive-layer LLM calls.

## Commands

### Run the LLM gateway

```bash
cd llm_gatewayV3
./run.sh                       # creates .venv with uv on first run, then starts on :8101
# health check:
curl -s http://localhost:8101/v1/routers | python3 -m json.tool
```

The gateway reads `../.env` (parent dir) for provider keys.

### Run the MCP server standalone (debugging)

```bash
python mcp_server.py           # stdio — for interactive testing, the agent normally spawns it
```

Requires `ddgs`, `crawl4ai`, `tavily`, plus the keys in `.env`.

### Run the agent

```bash
# Each of the four target queries from _internal/ASSIGNMENT.md:
uv run python agent6.py "<query A>"
# ...etc
```

Use `uv run` rather than activating venvs manually — this is in the constraints.

### Gateway test matrix

```bash
cd llm_gatewayV3
./.venv/bin/python tests/test_all_providers.py
```

Per-worker basic/tools/structured/cache/reasoning plus a routing column.

### Clean state between attempts

`state/` (agent memory, artifacts) is gitignored and intended to be wiped between assignment runs. The gateway's `gateway_v3.db` and the MCP server's `usage.json` and `sandbox/` persist separately.

## Gotchas

- The `_crawl4ai_fetch` fd redirect in [mcp_server.py:132](mcp_server.py#L132) is load-bearing — crawl4ai's Rich output otherwise corrupts JSON-RPC on stdout.
- `r.markdown` from crawl4ai is a `StringCompatibleMarkdown` (str subclass) that Pydantic serializes as `{}`. The server pulls `raw_markdown` / `fit_markdown` and forces `str()` — see [mcp_server.py:142](mcp_server.py#L142).
- Tavily monthly cap is 950 (soft, with 50 headroom on the 1,000 free-tier limit). Usage tracked in `usage.json` with monthly rollover.
- Gemini 3.x loops/degrades at `temperature=0` on schema-constrained calls. For determinism use Groq or Cerebras workers. See the gotchas section of [llm_gatewayV3/README.md](llm_gatewayV3/README.md) for the full list.
- Cerebras router model `llama3.1-8b` **deprecates 2026-05-27** — needs an override via `ROUTER_CEREBRAS_MODEL` or drop Cerebras from `ROUTER_ORDER` before then.
- `cache_system=true` is silently ignored on Gemini free-tier keys (paid feature).
