"""Clean-slate AI reply engine (v0).

This module replaces the removed LangGraph router with a deliberately small
contract that the platform can rely on while the next engine is designed:

- ``run()`` returns an :class:`AgentResult`; it never raises for model
  problems and never executes business actions itself.
- A configured model produces a single conversational answer guided by the
  published AI profile. Without a configured model a fixed fallback line is
  returned so conversations stay usable in development and tests.
- Customer-visible text is plain and human in tone: no robot labels, no
  decorative wrappers, only script normalization (simplified/traditional).

Rebuild notes: the next iteration should model the dialogue as an explicit
state machine (collect missing order fields one question at a time) on top of
this contract instead of re-growing implicit routing heuristics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy.orm import Session

from ..config import settings
from .agent_profiles import published_agent_configuration, render_agent_instructions
from .model_gateway import classify_model_error, invoke_model, model_turn

AI_OUTBOUND_LANGUAGE = "zh-TW"

_SUPPORTED_LANGUAGES = {"zh-CN", "zh-TW", "en"}

_DEFAULT_SYSTEM_PROMPT = (
    "你是一名真人線上客服,用簡短、自然、有溫度的中文回覆客戶。"
    "一次只問一個問題;不要暴露你是 AI,不要使用模板化的開場白或結尾。"
    "不確定的事實不要編造,先向客戶確認。"
)

_FALLBACK_ANSWERS = {
    "zh-CN": "收到，我先帮你记下来，稍后回复你。",
    "zh-TW": "收到，我先幫你記下來，稍後回覆你。",
    "en": "Got it. I have noted this down and will get back to you shortly.",
}

_ERROR_ANSWERS = {
    "zh-CN": "这个问题我帮你转给同事跟进，客服会尽快回复你，请稍等。",
    "zh-TW": "這個問題我幫你轉給同事跟進，客服會盡快回覆你，請稍等。",
    "en": "I am passing this to a colleague who will follow up with you shortly.",
}

_EXPLICIT_HANDOFF_TERMS = (
    "转人工",
    "轉人工",
    "人工客服",
    "真人客服",
    "真人服务",
    "真人服務",
    "找客服",
    "联系客服",
    "聯繫客服",
    "聯絡客服",
    "客服人员",
    "客服人員",
)
_EXPLICIT_HANDOFF_PATTERN = re.compile(
    r"\b(human agent|real person|speak to (?:a )?(?:human|agent|representative)|"
    r"customer service (?:agent|representative)|support representative)\b",
    re.IGNORECASE,
)


def is_explicit_handoff_request(message: str) -> bool:
    """True only when the customer clearly asks for a human.

    Terms stay specific so words like 人工智能 never trip this rule.
    """

    if any(term in message for term in _EXPLICIT_HANDOFF_TERMS):
        return True
    return bool(_EXPLICIT_HANDOFF_PATTERN.search(message))


@dataclass
class AgentResult:
    """What the platform needs in order to store and deliver an AI reply."""

    route: str
    answer: str
    handoff: bool = False
    sources: list[dict[str, Any]] = field(default_factory=list)
    reply_parts: list[str] | None = None
    awaiting_input: str | None = None
    language: str = AI_OUTBOUND_LANGUAGE
    reason: str | None = None
    action_proposals: list[dict[str, Any]] | None = None
    dialogue_state: dict[str, Any] = field(default_factory=dict)
    model_diagnostics: dict[str, Any] = field(default_factory=dict)
    context_query: str | None = None
    rental_period: dict[str, Any] | None = None
    agent_profile_version_id: int | None = None
    trace: dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=2)
def _script_converter(config_name: str):
    from opencc import OpenCC

    return OpenCC(config_name)


_TRADITIONAL_HINTS = set("這麼請問轉與為務時間產換貨訂號謝後價開關個邊國優")


def detect_language(message: str) -> str:
    """Pick the reply language from the customer's current message."""

    if any(character in _TRADITIONAL_HINTS for character in message):
        return "zh-TW"
    if re.search(r"[㐀-鿿]", message):
        simplified = _script_converter("t2s.json").convert(message)
        traditional = _script_converter("s2t.json").convert(message)
        if simplified != message and traditional == message:
            return "zh-TW"
        if simplified == message and traditional != message:
            return "zh-CN"
        return "zh-CN"
    if re.search(r"[A-Za-z]", message):
        return "en"
    return "zh-CN"


def normalize_outbound_text(answer: str, *, language: str | None = None) -> str:
    """Normalize customer-visible text to the selected message script."""

    target = language or AI_OUTBOUND_LANGUAGE
    if target == "zh-CN":
        return _script_converter("t2s.json").convert(answer)
    if target == "zh-TW":
        return _script_converter("s2t.json").convert(answer)
    return answer


_model: Any = None
_model_ready = False


def _get_model() -> Any:
    """Build the chat model lazily so tests can run without credentials."""

    global _model, _model_ready
    if _model_ready:
        return _model
    _model_ready = True
    if settings.openai_enabled:
        from langchain_openai import ChatOpenAI

        _model = ChatOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            timeout=settings.ai_model_timeout_seconds,
            max_retries=0,
            use_responses_api=(settings.openai_api_mode == "responses"),
            streaming=(settings.openai_api_mode == "responses"),
            store=False if settings.openai_api_mode == "responses" else None,
            reasoning_effort=settings.openai_reasoning_effort,
        )
    return _model


def reset_engine_for_tests() -> None:
    global _model, _model_ready
    _model = None
    _model_ready = False


def _history_messages(history: list[dict[str, str]]) -> list[Any]:
    messages: list[Any] = []
    for item in history:
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        if item.get("role") == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages


def run(
    db: Session,
    *,
    tenant_id: int,
    conversation_id: int,
    customer_name: str,
    message: str,
    history: list[dict[str, str]] | None = None,
    preferred_language: str | None = None,
    customer_phone: str = "",
) -> AgentResult:
    """Produce one conversational reply for a customer message."""

    del conversation_id, customer_name, customer_phone  # reserved for the next engine
    language = preferred_language if preferred_language in _SUPPORTED_LANGUAGES else None
    language = language or detect_language(message)

    if is_explicit_handoff_request(message):
        return AgentResult(
            route="handoff",
            answer=_ERROR_ANSWERS[language],
            handoff=True,
            language=language,
            reason="客户明确要求人工客服",
            agent_profile_version_id=None,
        )

    profile = published_agent_configuration(db, tenant_id)
    system_prompt = (
        render_agent_instructions(profile) if profile is not None else _DEFAULT_SYSTEM_PROMPT
    )
    language_names = {"zh-CN": "简体中文", "zh-TW": "繁體中文", "en": "English"}
    system_prompt += f"\n\n請始終用{language_names[language]}回覆。"

    model = _get_model()
    if model is None:
        return AgentResult(
            route="fallback",
            answer=_FALLBACK_ANSWERS[language],
            language=language,
            agent_profile_version_id=(profile or {}).get("version_id"),
        )

    messages = [SystemMessage(content=system_prompt)]
    messages.extend(_history_messages(history or []))
    messages.append(HumanMessage(content=message))
    try:
        with model_turn() as turn:
            response = invoke_model(model, messages, stage="chat")
            diagnostics = turn.snapshot()
    except Exception as exc:
        # Fail closed: a configured but unreachable model hands off to humans.
        return AgentResult(
            route="handoff",
            answer=_ERROR_ANSWERS[language],
            handoff=True,
            language=language,
            reason=f"model_{classify_model_error(exc)}",
            agent_profile_version_id=(profile or {}).get("version_id"),
        )
    text = str(getattr(response, "content", "") or "").strip()
    if not text:
        return AgentResult(
            route="fallback",
            answer=_FALLBACK_ANSWERS[language],
            language=language,
            model_diagnostics=diagnostics,
            agent_profile_version_id=(profile or {}).get("version_id"),
        )
    return AgentResult(
        route="chat",
        answer=text,
        language=language,
        model_diagnostics=diagnostics,
        agent_profile_version_id=(profile or {}).get("version_id"),
    )
