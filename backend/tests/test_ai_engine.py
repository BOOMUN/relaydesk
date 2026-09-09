from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from backend.app.database import SessionLocal
from backend.app.services import ai_engine


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake that replays a fixed list of AIMessages."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])


@pytest.fixture
def engine(monkeypatch):
    ai_engine.reset_engine_for_tests()
    saver = InMemorySaver()
    monkeypatch.setattr(ai_engine, "_checkpointer", saver)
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
    assert "转给同事" in result.answer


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
