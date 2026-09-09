"""Bounded model calls with redacted, shared health and per-answer diagnostics."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..config import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)
HEALTH_DIR = PROJECT_ROOT / "data" / "runtime"


class ModelCallBlocked(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass
class ModelTurn:
    started: float = field(default_factory=time.monotonic)
    calls: list[dict[str, Any]] = field(default_factory=list)
    blocked_models: set[str] = field(default_factory=set)
    fallback_used: bool = False
    failure_stage: str | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": list(self.calls),
            "call_count": sum(not call.get("skipped", False) for call in self.calls),
            "fallback_used": self.fallback_used,
            "failure_stage": self.failure_stage,
            "elapsed_ms": round((time.monotonic() - self.started) * 1000, 1),
        }


_turn: ContextVar[ModelTurn | None] = ContextVar("agent_model_turn", default=None)
_health_lock = threading.RLock()
_health: dict[str, Any] = {}
_circuit: dict[str, tuple[float, str]] = {}
_in_flight = 0


@contextmanager
def model_turn():
    existing = _turn.get()
    if existing is not None:
        yield existing
        return
    state = ModelTurn()
    token = _turn.set(state)
    try:
        yield state
    finally:
        _turn.reset(token)


def bounded_model_turn(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with model_turn() as turn:
            result = function(*args, **kwargs)
            if hasattr(result, "model_diagnostics"):
                result.model_diagnostics = turn.snapshot()
            return result
    return wrapped


def classify_model_error(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    # Inspect only for classification. Never log provider error bodies, which
    # may echo prompts, credentials or customer information.
    body = str(exc).casefold()
    name = type(exc).__name__.casefold()
    if status in (401, 403):
        return "auth_error"
    if status == 429 or "capacity" in body or "ratelimit" in name:
        return "busy"
    if "timeout" in name:
        return "timeout"
    if status in (400, 404, 422):
        return "unsupported_request"
    return "unavailable"


def _write_health() -> None:
    if not settings.openai_enabled:
        return
    # Share a redacted snapshot between the API and the durable webhook worker.
    # Atomic replacement prevents the health endpoint from reading half JSON.
    temporary: Path | None = None
    try:
        HEALTH_DIR.mkdir(parents=True, exist_ok=True)
        temporary = HEALTH_DIR / f".ai-health-{os.getpid()}-{uuid4().hex}.tmp"
        temporary.write_text(json.dumps(_health), encoding="utf-8")
        temporary.replace(HEALTH_DIR / "ai-model-health.json")
    except OSError:
        logger.warning("Could not persist model health snapshot")
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def model_health() -> dict[str, Any]:
    with _health_lock:
        snapshot = dict(_health)
        try:
            disk = json.loads((HEALTH_DIR / "ai-model-health.json").read_text(encoding="utf-8"))
            if isinstance(disk, dict) and disk.get("updated_at", "") > snapshot.get("updated_at", ""):
                snapshot = disk
        except (OSError, ValueError):
            pass
        if snapshot.get("model") != settings.openai_model:
            snapshot = {}
        status = snapshot.get("status", "unknown")
        if not settings.openai_enabled:
            status = "unconfigured"
        elif snapshot.get("updated_at"):
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(snapshot["updated_at"])).total_seconds()
                if age > 300:
                    status = "unknown"
            except (ValueError, TypeError):
                status = "unknown"
        return {
            "configured": settings.openai_enabled,
            "status": status,
            "model": settings.openai_model,
            "last_success_at": snapshot.get("last_success_at"),
            "last_error_code": snapshot.get("last_error_code"),
            "last_error_at": snapshot.get("last_error_at"),
            "updated_at": snapshot.get("updated_at"),
            "in_flight": _in_flight,
        }


def invoke_model(model: Any, value: Any, *, stage: str, config=None) -> Any:
    if _turn.get() is None:
        with model_turn():
            return invoke_model(model, value, stage=stage, config=config)
    global _in_flight
    turn = _turn.get()
    assert turn is not None
    model_name = settings.openai_model or "configured_model"
    elapsed = time.monotonic() - turn.started
    executed = sum(not call.get("skipped", False) for call in turn.calls)
    reason = None
    if executed >= settings.ai_max_model_calls_per_turn:
        reason = "call_budget_exceeded"
    elif elapsed + settings.ai_model_timeout_seconds > settings.ai_turn_timeout_seconds:
        reason = "turn_deadline_exceeded"
    elif model_name in turn.blocked_models:
        reason = "model_failed_this_turn"
    with _health_lock:
        circuit_until, circuit_reason = _circuit.get(model_name, (0, ""))
        if settings.openai_enabled and time.monotonic() < circuit_until:
            reason = reason or f"circuit_open:{circuit_reason}"
    if reason:
        turn.fallback_used = True
        turn.failure_stage = turn.failure_stage or stage
        turn.calls.append({"stage": stage, "error_code": reason, "skipped": True})
        raise ModelCallBlocked(reason)

    with _health_lock:
        _in_flight += 1
    started = time.monotonic()
    call: dict[str, Any] = {"stage": stage, "model": model_name}
    try:
        result = model.invoke(value, config=config) if config is not None else model.invoke(value)
        call["status"] = "success"
        usage = getattr(result, "usage_metadata", None)
        if isinstance(usage, dict):
            call["usage"] = {
                key: usage[key] for key in ("input_tokens", "output_tokens", "total_tokens")
                if isinstance(usage.get(key), int)
            }
        with _health_lock:
            now = datetime.now(timezone.utc).isoformat()
            _health.update(model=model_name, status="healthy", last_success_at=now,
                           last_error_code=None, updated_at=now)
            _circuit.pop(model_name, None)
        return result
    except Exception as exc:
        code = classify_model_error(exc)
        turn.blocked_models.add(model_name)
        turn.fallback_used = True
        turn.failure_stage = turn.failure_stage or stage
        call.update(status="failed", error_code=code, error_type=type(exc).__name__)
        with _health_lock:
            now = datetime.now(timezone.utc).isoformat()
            _health.update(model=model_name, status=code if code in {"busy", "auth_error"} else "unavailable",
                           last_error_code=code, last_error_at=now, updated_at=now)
            cooldown = settings.ai_model_cooldown_seconds
            if settings.openai_enabled:
                _circuit[model_name] = (time.monotonic() + cooldown, code)
        logger.warning("Model call failed stage=%s category=%s error_type=%s", stage, code, type(exc).__name__)
        raise
    finally:
        call["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        turn.calls.append(call)
        with _health_lock:
            _in_flight -= 1
            _write_health()


def reset_model_health() -> None:
    """Reset in-memory state for isolated tests; never erase runtime evidence."""
    with _health_lock:
        _health.clear()
        _circuit.clear()
