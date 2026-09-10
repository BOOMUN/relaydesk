from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from backend.app.database import SessionLocal
from backend.app.services import ai_engine


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake that replays a fixed list of AIMessages."""

    responses: list[AIMessage]
    calls: int = 0
    seen_messages: list[list[object]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        self.seen_messages.append(list(messages))
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])


class TimeoutThenAnswerModel(ScriptedChatModel):
    """Raises a timeout on the first model call, then answers normally."""

    failures: int = 1

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        if self.calls < self.failures:
            self.calls += 1
            raise TimeoutError("Request timed out.")
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.fixture
def engine(monkeypatch):
    ai_engine.reset_engine_for_tests()
    saver = InMemorySaver()
    store = InMemoryStore()
    monkeypatch.setattr(ai_engine, "_checkpointer", saver)
    monkeypatch.setattr(ai_engine, "_store", store)
    yield monkeypatch
    ai_engine.reset_engine_for_tests()


def _run(message: str, **kwargs):
    with SessionLocal() as db:
        return ai_engine.run(
            db,
            tenant_id=1,
            conversation_id=kwargs.pop("conversation_id", 900001),
            customer_name="测试客户",
            message=message,
            **kwargs,
        )


def test_explicit_handoff_short_circuits_without_model(engine):
    result = _run("我要转人工客服")
    assert result.handoff is True
    assert result.route == "handoff"
    # Simplified input still gets the Traditional reply.
    assert result.language == "zh-TW"
    assert "轉給同事" in result.answer


def test_english_explicit_handoff(engine):
    result = _run("Please connect me to a human agent")
    assert result.handoff is True
    assert result.language == "en"


def test_fallback_when_model_unconfigured(engine):
    engine.setattr(ai_engine, "_get_model", lambda: None)
    result = _run("你好")
    assert result.route == "fallback"
    assert result.handoff is False


def test_plain_chat_reply_with_scripted_model(engine):
    model = ScriptedChatModel(responses=[AIMessage(content="好的，两人共用一台就够。")])
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("你好，两个人去日本", session_id="t-chat-1")
    assert result.route == "chat"
    assert result.answer == "好的，两人共用一台就够。"
    assert result.handoff is False
    assert model.calls == 1


def test_single_timeout_is_retried_before_handoff(engine):
    model = TimeoutThenAnswerModel(
        responses=[AIMessage(content="好的，已为您记下。")],
        failures=1,
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("九月11号出发", session_id="t-timeout-1")
    assert result.handoff is False
    assert result.route == "chat"
    assert result.answer == "好的，已为您记下。"
    assert model.calls == 2


def test_persistent_timeout_hands_off_after_one_retry(engine):
    model = TimeoutThenAnswerModel(
        responses=[AIMessage(content="不应到达")],
        failures=99,
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("九月11号出发", session_id="t-timeout-2")
    assert result.handoff is True
    assert result.route == "handoff"
    assert result.reason == "model_TimeoutError"
    assert model.calls == 2


def test_ask_customer_interrupts_and_customer_reply_resumes(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ask_customer",
                        "args": {"question": "请问您哪天出发？"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="好的，10月3日出发已记下。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)

    first = _run("我想租日本wifi", session_id="t-ask-1")
    assert first.route == "clarify"
    assert first.awaiting_input == "customer_reply"
    assert "出发" in first.answer

    second = _run("10月3日", session_id="t-ask-1")
    assert second.route == "chat"
    assert second.answer == "好的，10月3日出发已记下。"
    assert model.calls == 2


def test_record_order_field_persists_across_turns(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "record_order_field",
                        "args": {"field": "destination", "value": "日本"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="已记录目的地为日本。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("下个月去日本", session_id="t-form-1")
    assert result.route == "chat"
    assert result.dialogue_state["order_form"] == {"destination": "日本"}


def test_handoff_tool_marks_result(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "request_human_handoff",
                        "args": {"reason": "客户要求退款"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="我帮你转给同事处理退款。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("我要退款", session_id="t-handoff-1")
    assert result.handoff is True
    assert result.route == "handoff"
    assert result.reason == "客户要求退款"
    assert "退款" in result.answer


def test_parallel_order_field_updates_merge(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "record_order_field",
                        "args": {"field": "destination", "value": "香港"},
                        "id": "call_parallel_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "record_order_field",
                        "args": {"field": "days", "value": "1天"},
                        "id": "call_parallel_2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="已记录香港和1天。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("我要租香港1天", session_id="t-parallel-form-1")

    assert result.route == "chat"
    assert result.dialogue_state["order_form"] == {"destination": "香港", "days": "1天"}


def test_customer_memory_persists_by_phone_across_conversations(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "record_order_field",
                        "args": {"field": "destination", "value": "日本"},
                        "id": "call_memory_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "record_order_field",
                        "args": {"field": "pickup_method", "value": "機場 A02 櫃檯"},
                        "id": "call_memory_2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="已記好，謝謝你。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    _run(
        "我想去日本，想在機場取機",
        session_id="t-memory-first",
        conversation_id=910001,
        customer_phone="+852 9876 5432",
    )

    returning_model = ScriptedChatModel(responses=[AIMessage(content="還是照上次安排嗎？")])
    engine.setattr(ai_engine, "_get_model", lambda: returning_model)
    result = _run(
        "我又要租WiFi",
        session_id="t-memory-second",
        conversation_id=910002,
        customer_phone="+852-9876-5432",
    )

    assert result.route == "chat"
    system_prompt = str(returning_model.seen_messages[-1][0].content)
    assert "老客戶上次資料" in system_prompt
    assert "目的地=日本" in system_prompt
    assert "取还方式=機場 A02 櫃檯" in system_prompt


def test_pricing_subagent_runs_in_isolation_and_main_agent_answers(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "查日本5天WiFi當前價格和總價",
                            "subagent_type": "pricing_specialist",
                        },
                        "id": "call_task_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="日本5天單價HK$150，總價HK$150。"),
            AIMessage(content="5天價格是HK$150，含機場自取。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    result = _run("日本5天多少錢？", session_id="t-subagent-1")

    assert result.route == "chat"
    assert result.answer == "5天價格是HK$150，含機場自取。"
    assert model.calls == 3


def test_long_history_is_summarized_before_the_final_model_call(engine):
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="客戶正在租WiFi，已完成身份和行程資料確認。"),
            AIMessage(content="已幫你續算好。"),
        ]
    )
    engine.setattr(ai_engine, "_get_model", lambda: model)
    history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"歷史輪次{index}：" + "細節" * 180}
        for index in range(40)
    ]
    result = _run("繼續", session_id="t-summary-1", history=history)

    assert result.route == "chat"
    assert result.answer == "已幫你續算好。"
    assert model.calls == 2


@pytest.mark.parametrize(
    "message,expected",
    [
        # Simplified Chinese input now replies in Traditional Chinese.
        ("你好，多少钱", "zh-TW"),
        ("這是繁體", "zh-TW"),
        # Chinese mixed with Latin brand/keywords stays Chinese.
        ("WiFi 蛋怎麼收費", "zh-TW"),
        ("请问 pickup at airport 可以吗", "zh-TW"),
        ("在日本用 WhatsApp 联系你们行吗", "zh-TW"),
        # Pure English replies in English.
        ("how much for 3 days", "en"),
        ("Do you have WiFi egg rental?", "en"),
        # Boundary: Latin-only brand terms with no CJK count as English.
        ("WiFi 5G", "en"),
        # No CJK and no Latin (emoji, digits) defaults to Traditional Chinese.
        ("😀", "zh-TW"),
        ("85212345678", "zh-TW"),
    ],
)
def test_detect_language_boundaries(message, expected):
    assert ai_engine.detect_language(message) == expected
