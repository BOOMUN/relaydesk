from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import func, select

from backend.app.actions import ActionContext, propose_action
from backend.app.channels.demo import DemoChannelProvider
from backend.app.database import SessionLocal
from backend.app.models import (
    ActionExecution,
    ChannelWebhookEvent,
    Conversation,
    Message,
    utcnow,
)
from backend.app.services.webhook_lease import (
    WebhookLeaseLostError,
    webhook_lease_scope,
)


def _demo_conversation(client, phone: str) -> int:
    response = client.post(
        "/api/demo/inbound",
        json={
            "phone": phone,
            "display_name": "Action recovery customer",
            "body": "I need a human agent",
        },
    )
    assert response.status_code == 201
    return int(response.json()["conversation"]["id"])


def _send_arguments(conversation_id: int) -> dict:
    return {
        "conversation_id": conversation_id,
        "body": "Recovered action reply",
        "sender_type": "system",
        "sender_name": "Recovery test",
    }


def _lease_event(db, conversation: Conversation, *, key: str, token: str):
    event = ChannelWebhookEvent(
        tenant_id=conversation.tenant_id,
        channel_account_id=conversation.channel_account_id,
        provider="demo",
        account_key="action-recovery-account",
        event_key=key,
        event_type="message",
        external_message_id=key,
        payload_hash=key.ljust(64, "0")[:64],
        payload_json={"sender_id": "action-recovery-sender", "body": "test"},
        status="processing",
        attempt_count=1,
        max_attempts=3,
        lease_until=utcnow() + timedelta(minutes=2),
        lock_token=token,
    )
    db.add(event)
    db.commit()
    db.refresh(event)
    return event


def test_existing_proposed_send_resumes_once(authenticated_client, monkeypatch):
    conversation_id = _demo_conversation(
        authenticated_client, "+85262000001"
    )
    sent: list[str] = []
    original_send = DemoChannelProvider.send

    def tracked_send(self, outbound):
        sent.append(outbound.text)
        return original_send(self, outbound)

    monkeypatch.setattr(DemoChannelProvider, "send", tracked_send)
    arguments = _send_arguments(conversation_id)
    context = ActionContext.for_system(1)
    with SessionLocal() as db:
        proposed = propose_action(
            db,
            context,
            "whatsapp.text.send",
            arguments,
            idempotency_key="recover-proposed-send",
            auto_execute=False,
        )
        assert proposed.status == "proposed"

        resumed = propose_action(
            db,
            context,
            "whatsapp.text.send",
            arguments,
            idempotency_key="recover-proposed-send",
        )
        repeated = propose_action(
            db,
            context,
            "whatsapp.text.send",
            arguments,
            idempotency_key="recover-proposed-send",
        )

        assert resumed.id == repeated.id == proposed.id
        assert resumed.status == repeated.status == "succeeded"
        assert db.scalar(
            select(func.count(Message.id)).where(
                Message.conversation_id == conversation_id,
                Message.body == arguments["body"],
            )
        ) == 1
    assert sent == [arguments["body"]]


def test_running_webhook_send_becomes_unknown_without_resending(
    authenticated_client, monkeypatch
):
    conversation_id = _demo_conversation(
        authenticated_client, "+85262000002"
    )
    sent: list[str] = []
    monkeypatch.setattr(
        DemoChannelProvider,
        "send",
        lambda self, outbound: sent.append(outbound.text),
    )
    arguments = _send_arguments(conversation_id)
    context = ActionContext.for_system(1)

    with SessionLocal() as db:
        conversation = db.get(Conversation, conversation_id)
        assert conversation is not None
        execution = propose_action(
            db,
            context,
            "whatsapp.text.send",
            arguments,
            idempotency_key="interrupted-running-send",
            auto_execute=False,
        )
        execution.status = "running"
        execution.attempt_count = 1
        db.commit()
        event = _lease_event(
            db, conversation, key="running-send-event", token="current-token"
        )

        with webhook_lease_scope(event.id, "current-token"):
            recovered = propose_action(
                db,
                context,
                "whatsapp.text.send",
                arguments,
                idempotency_key="interrupted-running-send",
            )

        assert recovered.status == "failed"
        assert recovered.error_code == "delivery_outcome_unknown"
        assert recovered.result_json["manual_retry_allowed"] is False
    assert sent == []


def test_lost_webhook_lease_fences_action_before_provider_send(
    authenticated_client, monkeypatch
):
    conversation_id = _demo_conversation(
        authenticated_client, "+85262000003"
    )
    sent: list[str] = []
    monkeypatch.setattr(
        DemoChannelProvider,
        "send",
        lambda self, outbound: sent.append(outbound.text),
    )
    arguments = _send_arguments(conversation_id)
    context = ActionContext.for_system(1)

    with SessionLocal() as db:
        conversation = db.get(Conversation, conversation_id)
        assert conversation is not None
        event = _lease_event(
            db, conversation, key="lost-lease-event", token="new-owner-token"
        )
        with webhook_lease_scope(event.id, "stale-worker-token"):
            with pytest.raises(WebhookLeaseLostError):
                propose_action(
                    db,
                    context,
                    "whatsapp.text.send",
                    arguments,
                    idempotency_key="lost-lease-send",
                )

        assert db.scalar(
            select(func.count(ActionExecution.id)).where(
                ActionExecution.idempotency_key == "lost-lease-send"
            )
        ) == 0
    assert sent == []
