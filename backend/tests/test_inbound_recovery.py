from datetime import timedelta

import pytest
from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.models import Conversation, Message, utcnow
from backend.app.services import conversations
from backend.app.services.agent import AgentResult
from backend.app.services.conversation_sessions import CONTEXT_CLOSE_DUE_AT_KEY, CONTEXT_SESSION_ID_KEY


def inbound(db, key="recover-1", body="Hello", phone="+85250000001"):
    return conversations.receive_inbound(
        db, tenant_id=1, wa_id=phone, phone=phone, display_name="Recovery test",
        body=body, external_id=key,
    )


def answer(**kwargs):
    return AgentResult(route="knowledge", answer="Confirmed answer.", handoff=False,
                       sources=[], language="en", **kwargs)


def test_committed_inbound_resumes_after_generation_crash(authenticated_client, monkeypatch):
    calls = []
    def run(db, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("Simulated worker interruption")
        return answer()
    monkeypatch.setattr(conversations.support_agent_workflow, "run", run)
    with SessionLocal() as db:
        with pytest.raises(RuntimeError):
            inbound(db)
    with SessionLocal() as db:
        result = inbound(db)
        assert len(result.conversation.messages) == 2
        assert result.conversation.messages[0].metadata_json["ai_processing_state"] == "completed"
        inbound(db)
        assert len(db.scalars(select(Message)).all()) == 2
    assert len(calls) == 2


def test_partial_reply_replays_saved_plan_without_resending_first_part(authenticated_client, monkeypatch):
    generated = []
    def run(db, **kwargs):
        generated.append(True)
        return answer(reply_parts=["First confirmed detail.", "Second confirmed detail."])
    monkeypatch.setattr(conversations.support_agent_workflow, "run", run)
    original_send = conversations.send_text_action
    sent = []
    def fail_second(db, conversation, **kwargs):
        if kwargs["idempotency_key"].endswith(":2"):
            raise RuntimeError("Worker stopped between parts")
        sent.append(kwargs["body"])
        return original_send(db, conversation, **kwargs)
    monkeypatch.setattr(conversations, "send_text_action", fail_second)
    with SessionLocal() as db:
        with pytest.raises(RuntimeError):
            inbound(db)
    def resume_send(db, conversation, **kwargs):
        sent.append(kwargs["body"])
        return original_send(db, conversation, **kwargs)
    monkeypatch.setattr(conversations, "send_text_action", resume_send)
    with SessionLocal() as db:
        result = inbound(db)
        assert len(result.conversation.messages) == 3
        assert result.conversation.unread_count == 1
        assert "ai_reply_plan" not in result.conversation.messages[0].metadata_json
    assert len(generated) == 1
    assert len(sent) == 2
    assert sent[0] != sent[1]


def test_dialogue_state_and_real_roles_persist_only_in_active_session(authenticated_client, monkeypatch):
    calls = []
    state = {"context": {"entities": {"destination": "Japan"}}}
    def run(db, **kwargs):
        calls.append(kwargs)
        return answer(dialogue_state=state)
    monkeypatch.setattr(conversations.support_agent_workflow, "run", run)
    with SessionLocal() as db:
        first = inbound(db)
        second = inbound(db, key="recover-2", body="Tell me more")
        assert calls[1]["previous_dialogue_state"] == state
        assert calls[1]["history"][0] == {"role": "user", "content": "Hello"}
        assert calls[1]["history"][1]["role"] == "assistant"
        previous_inbound = db.scalar(select(Message).where(Message.external_id == "recover-2"))
        old_session = previous_inbound.metadata_json[CONTEXT_SESSION_ID_KEY]
        previous_inbound.metadata_json = {**previous_inbound.metadata_json,
            CONTEXT_CLOSE_DUE_AT_KEY: (utcnow() - timedelta(seconds=1)).isoformat()}
        db.commit()
        third = inbound(db, key="recover-3", body="A new question")
        new_inbound = db.scalar(select(Message).where(Message.external_id == "recover-3"))
        assert new_inbound.metadata_json[CONTEXT_SESSION_ID_KEY] != old_session
        assert "previous_dialogue_state" not in calls[2]
        assert calls[2]["history"] == []


def test_saved_reply_does_not_send_after_staff_pauses_ai(authenticated_client, monkeypatch):
    monkeypatch.setattr(conversations.support_agent_workflow, "run", lambda db, **kwargs: answer())
    original_send = conversations.send_text_action
    def interrupted(*args, **kwargs):
        raise RuntimeError("Stopped before delivery")
    monkeypatch.setattr(conversations, "send_text_action", interrupted)
    with SessionLocal() as db:
        with pytest.raises(RuntimeError):
            inbound(db)
    with SessionLocal() as db:
        conversation = db.scalar(select(Conversation))
        conversation.ai_enabled = False
        db.commit()
    monkeypatch.setattr(conversations, "send_text_action", original_send)
    with SessionLocal() as db:
        result = inbound(db)
        assert result.agent_result is None
        assert len(result.conversation.messages) == 1
        metadata = result.conversation.messages[0].metadata_json
        assert metadata["ai_processing_state"] == "completed"
        assert metadata["ai_processing_skip_reason"] == "human_ownership_or_blocked"
