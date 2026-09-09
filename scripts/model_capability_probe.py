"""Probe the configured OpenAI-compatible model without customer data.

Exit zero only when plain generation, structured output and forced tool
calling all work through the configured request shape. Output is intentionally
redacted so provider responses cannot leak keys or prompts into deployment
logs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


class ProbeShape(BaseModel):
    result: Literal["ok"]


def main() -> int:
    from backend.app.config import settings
    from backend.app.services.model_gateway import invoke_model, model_health, model_turn
    from langchain_openai import ChatOpenAI

    if not settings.openai_enabled:
        print(json.dumps({"status": "failed", "reason": "unconfigured"}))
        return 1
    kwargs = {
        "api_key": settings.openai_api_key,
        "base_url": settings.openai_base_url,
        "model": settings.openai_model,
        "timeout": settings.ai_model_timeout_seconds,
        "max_retries": 0,
        "use_responses_api": settings.openai_api_mode == "responses",
        "streaming": settings.openai_api_mode == "responses",
        "store": False if settings.openai_api_mode == "responses" else None,
        "reasoning_effort": settings.openai_reasoning_effort,
    }
    model = ChatOpenAI(**kwargs)
    checks: dict[str, object] = {}

    started = time.monotonic()
    try:
        with model_turn():
            answer = invoke_model(model, "Reply with OK only. This is a connection check.", stage="probe_generation")
        checks["generation"] = bool(getattr(answer, "content", ""))
    except Exception as exc:
        checks["generation"] = False
        checks["generation_error"] = type(exc).__name__

    try:
        structured = model.with_structured_output(ProbeShape)
        with model_turn():
            value = invoke_model(structured, "Return result=ok.", stage="probe_structured")
        checks["structured"] = getattr(value, "result", None) == "ok"
    except Exception as exc:
        checks["structured"] = False
        checks["structured_error"] = type(exc).__name__

    @tool
    def connection_check() -> str:
        """Return a harmless local connectivity check result."""
        return "ok"

    try:
        bind_kwargs = {}
        if settings.openai_parallel_tool_calls_mode == "disabled":
            bind_kwargs["parallel_tool_calls"] = False
        elif settings.openai_parallel_tool_calls_mode == "enabled":
            bind_kwargs["parallel_tool_calls"] = True
        bound = model.bind_tools([connection_check], tool_choice="connection_check", **bind_kwargs)
        with model_turn():
            result = invoke_model(bound, "Call connection_check.", stage="probe_tool")
        calls = getattr(result, "tool_calls", []) or []
        checks["tool_call"] = any(item.get("name") == "connection_check" for item in calls)
    except Exception as exc:
        checks["tool_call"] = False
        checks["tool_error"] = type(exc).__name__

    passed = all(checks.get(key) is True for key in ("generation", "structured", "tool_call"))
    print(json.dumps({"status": "passed" if passed else "failed", "model": settings.openai_model,
                      "api_mode": settings.openai_api_mode, "checks": checks,
                      "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                      "health": model_health()}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
