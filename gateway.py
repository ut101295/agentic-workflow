"""Thin HTTP helper for the LLM Gateway V3 on port 8101.

Every cognitive layer routes through this single function so the agent has
exactly one place where a gateway call shape is defined.

On transient gateway errors (5xx), the helper retries once with a different
provider so a single rate-limited worker doesn't kill an iteration.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import httpx

GATEWAY_URL = os.getenv("LLM_GATEWAY_V3_URL", "http://localhost:8101")
GATEWAY_TIMEOUT = float(os.getenv("LLM_GATEWAY_V3_TIMEOUT", "600"))

# Failover chain used when the first attempt returns 5xx. We try alternative
# strong providers before giving up.
_FAILOVER_PROVIDERS = ["g", "gr", "n", "c"]


def _post(body: dict[str, Any]) -> httpx.Response:
    return httpx.post(f"{GATEWAY_URL}/v1/chat", json=body, timeout=GATEWAY_TIMEOUT)


def gateway_chat(*,
                 messages: Optional[list[dict[str, Any]]] = None,
                 prompt: Optional[str] = None,
                 system: Optional[str] = None,
                 provider: Optional[str] = None,
                 model: Optional[str] = None,
                 max_tokens: int = 2048,
                 temperature: float = 0.7,
                 tools: Optional[list[dict[str, Any]]] = None,
                 tool_choice: Optional[Any] = None,
                 response_format: Optional[dict[str, Any]] = None,
                 auto_route: Optional[str] = None,
                 reasoning: Optional[str] = None,
                 cache_system: Optional[bool] = None) -> dict[str, Any]:
    base: dict[str, Any] = {
        "messages": messages, "prompt": prompt, "system": system,
        "provider": provider, "model": model,
        "max_tokens": max_tokens, "temperature": temperature, "stream": False,
        "tools": tools, "tool_choice": tool_choice,
        "response_format": response_format,
        "auto_route": auto_route, "reasoning": reasoning,
        "cache_system": cache_system,
    }
    base = {k: v for k, v in base.items() if v is not None}

    # First attempt: whatever the caller asked for.
    try:
        r = _post(base)
        if r.status_code < 500:
            r.raise_for_status()
            return r.json()
        last_err = httpx.HTTPStatusError(
            f"upstream {r.status_code}", request=r.request, response=r,
        )
    except (httpx.TransportError, httpx.HTTPStatusError) as e:
        last_err = e

    # Failover: try alternative providers, skipping the one we just tried.
    tried = {base.get("provider")}
    for alt in _FAILOVER_PROVIDERS:
        if alt in tried:
            continue
        tried.add(alt)
        body = dict(base)
        body["provider"] = alt
        body.pop("auto_route", None)        # explicit provider supersedes routing
        # Gemini loops at low temp; keep its temperature near 1.0 when it's the fallback.
        if alt == "g" and body.get("temperature", 0.7) < 0.7:
            body["temperature"] = 1.0
        try:
            time.sleep(0.4)                 # tiny breather between attempts
            r = _post(body)
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()
            last_err = httpx.HTTPStatusError(
                f"upstream {r.status_code}", request=r.request, response=r,
            )
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            last_err = e
    raise last_err


def gateway_alive() -> bool:
    try:
        r = httpx.get(f"{GATEWAY_URL}/v1/routers", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


def gateway_alive() -> bool:
    try:
        r = httpx.get(f"{GATEWAY_URL}/v1/routers", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False
