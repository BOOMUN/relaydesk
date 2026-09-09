"""AI customer-service engine built on Deep Agents (LangGraph runtime).

Design rules for this module:

- Only official harness capabilities are used: ``create_deep_agent`` tools,
  ``interrupt()`` for customer questions, ``SqliteSaver`` checkpoints for
  cross-turn state, and a ``DeepAgentState`` extension for the order form.
  No home-grown skill or routing frameworks.
- ``run()`` keeps the platform contract: it returns an :class:`AgentResult`,
  never raises for model problems, and never executes business actions
  itself (handoff stays a proposal executed by the platform action layer).
- Customer-visible text is plain and human in tone: no robot labels, only
  script normalization (simplified/traditional).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from deepagents import create_deep_agent
from deepagents.graph import DeepAgentState
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command, interrupt
from langgraph.prebuilt import ToolRuntime
from sqlalchemy.orm import Session

from ..config import settings
from .agent_profiles import published_agent_configuration, render_agent_instructions
from .knowledge import retrieve_knowledge
from .product_price_query import build_product_price_tool

AI_OUTBOUND_LANGUAGE = "zh-TW"

_SUPPORTED_LANGUAGES = {"zh-CN", "zh-TW", "en"}

# The order form the agent fills in one field at a time (基础四件套).
ORDER_FIELDS: tuple[tuple[str, str], ...] = (
    ("destination", "目的地"),
    ("days", "使用天数"),
    ("departure_date", "出发日期"),
    ("pickup_method", "取还方式"),
)

_DEFAULT_SYSTEM_PROMPT = (
    "你是爽WiFi的真人在線客服,通過 WhatsApp 與客戶對話。"
    "用簡短、自然、有溫度的中文回覆,不要暴露你是 AI。"
)

_BEHAVIOR_RULES = """

行為準則:
- 一次只問一個問題;不要使用模板化的開場白或結尾。
- 客戶想租賃或購買產品時,用 record_order_field 逐項記錄四個字段:
  destination(目的地)、days(使用天數)、departure_date(出發日期)、
  pickup_method(取還方式,如機場自取/速遞)。
- 詢問 pickup_method 時列出真實選項:機場 A02 櫃檯(24 小時)、觀塘辦事處、
  速遞工商地址(+$10)、速遞住宅/偏遠地址(+$30);
  速遞需至少三個工作天前落單,時間緊的客戶要提醒。
- 缺少哪個字段,就用 ask_customer 問哪個字段;客戶已回答過的不要重複問。
- 四個字段齊了之後,用一段話跟客戶核對全部信息。
- 報價前必須用 search_product_prices 查實時目錄價格,禁止憑記憶報價。
- 政策、取還機、故障類問題先用 search_knowledge 查知識庫。
- 客戶消息含糊或像打錯字時,用 ask_customer 確認,不要猜。
  例如客戶輸入「essim」時,應問「您是想咨詢 eSIM 嗎?」,
  客戶確認後再按 eSIM 繼續處理;不要直接轉人工。
- 客戶明確要求人工,或你確實無法處理時,調用 request_human_handoff。
"""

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


class CustomerServiceState(DeepAgentState, total=False):
    """Deep agent state plus the order form being collected."""

    order_form: dict[str, str]
    handoff_reason: str | None


def _build_tools(db: Session, tenant_id: int, language: str) -> list[Any]:
    """Tenant-scoped tool instances; all read-only except state updates."""

    @tool
    def search_knowledge(query: str) -> str:
        """Search the verified knowledge base for policies, pickup/return
        arrangements, and troubleshooting guides. Returns matching excerpts."""

        documents = retrieve_knowledge(db, tenant_id, query, limit=3)
        if not documents:
            return "知识库没有找到相关内容。"
        return "\n\n".join(doc.page_content[:1200] for doc in documents)

    search_product_prices = build_product_price_tool(db, tenant_id, language)

    @tool
    def ask_customer(question: str) -> str:
        """Ask the customer one question and wait for their reply. Use this
        whenever information is missing or the customer's message is unclear.
        The customer's next message is returned as this tool's result."""

        return interrupt({"question": question})

    @tool
    def record_order_field(
        field: str,
        value: str,
        runtime: ToolRuntime,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Record one collected order field. field must be one of:
        destination, days, departure_date, pickup_method."""

        allowed = {name for name, _ in ORDER_FIELDS}
        if field not in allowed:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            f"未知字段 {field},可用字段:{', '.join(sorted(allowed))}",
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )
        form = dict(runtime.state.get("order_form") or {})
        form[field] = value
        return Command(
            update={
                "order_form": form,
                "messages": [
                    ToolMessage(f"已记录 {field} = {value}", tool_call_id=tool_call_id)
                ],
            }
        )

    @tool
    def request_human_handoff(
        reason: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Hand the conversation to a human agent. Use when the customer
        explicitly asks for a human or the request is beyond your scope."""

        return Command(
            update={
                "handoff_reason": reason[:500],
                "messages": [
                    ToolMessage("已通知人工客服跟进。", tool_call_id=tool_call_id)
                ],
            }
        )

    return [
        search_knowledge,
        search_product_prices,
        ask_customer,
        record_order_field,
        request_human_handoff,
    ]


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


_checkpointer: Any = None


def _get_checkpointer() -> Any:
    """Shared durable checkpointer (LangGraph official SqliteSaver)."""

    global _checkpointer
    if _checkpointer is None:
        path = Path("data/langgraph_checkpoints.db")
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, check_same_thread=False)
        _checkpointer = SqliteSaver(connection)
        _checkpointer.setup()
    return _checkpointer


def reset_engine_for_tests() -> None:
    global _model, _model_ready, _checkpointer
    _model = None
    _model_ready = False
    _checkpointer = None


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


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(parts).strip()
    return ""


def _system_prompt(profile: dict[str, Any] | None, language: str) -> str:
    base = (
        render_agent_instructions(profile) if profile is not None else _DEFAULT_SYSTEM_PROMPT
    )
    language_names = {"zh-CN": "简体中文", "zh-TW": "繁體中文", "en": "English"}
    return f"{base}{_BEHAVIOR_RULES}\n請始終用{language_names[language]}回覆。"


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
    session_id: str | None = None,
) -> AgentResult:
    """Produce one conversational reply for a customer message."""

    del customer_name, customer_phone  # reserved for future personalization
    language = preferred_language if preferred_language in _SUPPORTED_LANGUAGES else None
    language = language or detect_language(message)

    profile = published_agent_configuration(db, tenant_id)
    version_id = (profile or {}).get("version_id")

    if is_explicit_handoff_request(message):
        return AgentResult(
            route="handoff",
            answer=_ERROR_ANSWERS[language],
            handoff=True,
            language=language,
            reason="客户明确要求人工客服",
            agent_profile_version_id=version_id,
        )

    model = _get_model()
    if model is None:
        return AgentResult(
            route="fallback",
            answer=_FALLBACK_ANSWERS[language],
            language=language,
            agent_profile_version_id=version_id,
        )

    agent = create_deep_agent(
        model=model,
        tools=_build_tools(db, tenant_id, language),
        system_prompt=_system_prompt(profile, language),
        state_schema=CustomerServiceState,
        checkpointer=_get_checkpointer(),
        name="songwifi-customer-service",
    )
    thread_id = f"t{tenant_id}:" + (f"s{session_id}" if session_id else f"c{conversation_id}")
    config = {"configurable": {"thread_id": thread_id}}

    try:
        state = agent.get_state(config)
        if state.next:
            # The graph is parked at an ask_customer interrupt: the incoming
            # message is the customer's answer, so resume with it.
            payload: Any = Command(resume=message)
        else:
            seeded = [] if state.values.get("messages") else _history_messages(history or [])
            payload = {"messages": [*seeded, HumanMessage(content=message)]}
        result = agent.invoke(payload, config=config)
    except Exception as exc:
        # Fail closed: a configured but unreachable/broken model hands off.
        return AgentResult(
            route="handoff",
            answer=_ERROR_ANSWERS[language],
            handoff=True,
            language=language,
            reason=f"model_{type(exc).__name__}"[:500],
            agent_profile_version_id=version_id,
        )

    interrupted = result.get("__interrupt__")
    if interrupted:
        value = interrupted[0].value
        question = (
            str(value.get("question") or "").strip()
            if isinstance(value, dict)
            else str(value).strip()
        )
        if not question:
            question = _FALLBACK_ANSWERS[language]
        return AgentResult(
            route="clarify",
            answer=question,
            awaiting_input="customer_reply",
            language=language,
            dialogue_state={"thread_id": thread_id},
            agent_profile_version_id=version_id,
        )

    messages = result.get("messages") or []
    answer = ""
    for item in reversed(messages):
        if isinstance(item, AIMessage) and not item.tool_calls:
            answer = _message_text(item.content)
            break
    handoff_reason = result.get("handoff_reason")
    order_form = result.get("order_form") or {}
    dialogue_state = {"thread_id": thread_id, "order_form": dict(order_form)}
    if handoff_reason:
        # Consume the one-shot handoff flag so a later turn on the same
        # thread (e.g. staff re-enables AI) does not hand off again.
        agent.update_state(config, {"handoff_reason": None})
        return AgentResult(
            route="handoff",
            answer=answer or _ERROR_ANSWERS[language],
            handoff=True,
            language=language,
            reason=str(handoff_reason)[:500],
            dialogue_state=dialogue_state,
            agent_profile_version_id=version_id,
        )
    if not answer:
        return AgentResult(
            route="fallback",
            answer=_FALLBACK_ANSWERS[language],
            language=language,
            dialogue_state=dialogue_state,
            agent_profile_version_id=version_id,
        )
    return AgentResult(
        route="chat",
        answer=answer,
        language=language,
        dialogue_state=dialogue_state,
        agent_profile_version_id=version_id,
    )
