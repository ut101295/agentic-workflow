"""Pure dispatcher. No LLM call.

Takes a ToolCall, calls MCP, returns (descriptor_text, artifact_id_or_None).
Two safety nets:
  - Reject art:... values in tool arguments (Decision should read attached bytes).
  - Push large results to ArtifactStore and return a short descriptor.
"""
from __future__ import annotations

from typing import Optional

from mcp import ClientSession

from artifacts import artifacts
from schemas import ToolCall

ARTIFACT_THRESHOLD_BYTES = 4096


def _collapse(result) -> str:
    """Collapse MCP CallToolResult content blocks into a single string."""
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(block))
    return "\n".join(parts)


def _has_artifact_handle(arguments: dict) -> Optional[str]:
    for k, v in arguments.items():
        if isinstance(v, str) and v.startswith("art:"):
            return f"argument '{k}' is an artifact handle ({v[:24]}...). " \
                   "Artifact handles are internal; do not pass them to MCP tools. " \
                   "Read the bytes from ATTACHED ARTIFACTS in your prompt instead."
    return None


async def execute(session: ClientSession, tool_call: ToolCall) -> tuple[str, Optional[str]]:
    guard = _has_artifact_handle(tool_call.arguments)
    if guard is not None:
        return f"[error] {guard}", None

    try:
        result = await session.call_tool(tool_call.name, arguments=tool_call.arguments)
    except Exception as e:
        return f"[error] tool {tool_call.name} raised: {e!r}", None

    text = _collapse(result)
    if not text:
        return "[empty result]", None

    blob = text.encode("utf-8", errors="replace")
    if len(blob) <= ARTIFACT_THRESHOLD_BYTES:
        return text, None

    descriptor_src = next(iter(tool_call.arguments.values()), tool_call.name)
    art_id = artifacts.put(
        blob,
        content_type="text/markdown" if tool_call.name == "fetch_url" else "text/plain",
        source=f"{tool_call.name}:{descriptor_src!s:.80}",
        descriptor=f"{tool_call.name} result, {len(blob)} bytes",
    )
    preview = text[:300].replace("\n", " ")
    return f"[artifact {art_id}, {len(blob)} bytes] preview: {preview}", art_id
