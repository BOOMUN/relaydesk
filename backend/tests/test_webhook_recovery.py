from datetime import timedelta

from backend.app.api import webhooks
from backend.app.channels import ensure_default_channel_account
from backend.app.database import SessionLocal
from backend.app.models import ChannelWebhookEvent, utcnow


def add_event(key, *, status="received", attempts=0, due=None, lease=None, sender="test-sender"):
    with SessionLocal() as db:
        account = ensure_default_channel_account(db, 1)
        row = ChannelWebhookEvent(
            tenant_id=1, channel_account_id=account.id, provider="demo", account_key="test-account",
            event_key=key, event_type="message", external_message_id=key,
            payload_hash="a" * 64, payload_json={"sender_id": sender, "body": "test"},
            status=status, attempt_count=attempts, max_attempts=3,
            next_attempt_at=due, lease_until=lease,
        )
        db.add(row)
        db.commit()
        return row.id


def test_expired_lease_is_recovered_once(authenticated_client, monkeypatch):
    calls = []
    monkeypatch.setattr(webhooks, "receive_inbound", lambda db, **kwargs: calls.append(kwargs["external_id"]))
    event_id = add_event("expired", status="processing", attempts=1, lease=utcnow() - timedelta(seconds=1))
    assert webhooks.process_pending_events() == 1
    assert webhooks.process_pending_events() == 0
    with SessionLocal() as db:
        row = db.get(ChannelWebhookEvent, event_id)
        assert row.status == "processed"
        assert row.attempt_count == 2
        assert row.lock_token is None
    assert calls == ["expired"]


def test_retry_backoff_blocks_later_message_from_same_customer(authenticated_client, monkeypatch):
    calls = []
    first = add_event("first", status="failed", attempts=1, due=utcnow() + timedelta(seconds=60))
    add_event("second")
    monkeypatch.setattr(webhooks, "receive_inbound", lambda db, **kwargs: calls.append(kwargs["external_id"]))
    assert webhooks.process_pending_events() == 0
    with SessionLocal() as db:
        row = db.get(ChannelWebhookEvent, first)
        row.next_attempt_at = utcnow() - timedelta(seconds=1)
        db.commit()
    assert webhooks.process_pending_events() == 1
    assert webhooks.process_pending_events() == 1
    assert calls == ["first", "second"]


def test_failures_are_redacted_and_scheduled_for_retry(authenticated_client, monkeypatch):
    event_id = add_event("retry")
    def fail(db, **kwargs):
        raise RuntimeError("credential-SECRET and customer body")
    monkeypatch.setattr(webhooks, "receive_inbound", fail)
    assert webhooks.process_pending_events() == 1
    with SessionLocal() as db:
        row = db.get(ChannelWebhookEvent, event_id)
        assert row.status == "failed"
        assert row.error_code == "RuntimeError"
        assert "SECRET" not in row.failure_reason
        assert row.next_attempt_at is not None


def test_held_history_and_exhausted_events_do_not_send(authenticated_client, monkeypatch):
    calls = []
    monkeypatch.setattr(webhooks, "receive_inbound", lambda db, **kwargs: calls.append(kwargs))
    add_event("historical", status="held")
    exhausted = add_event("exhausted", status="failed", attempts=3)
    assert webhooks.process_pending_events() == 0
    with SessionLocal() as db:
        assert db.get(ChannelWebhookEvent, exhausted).status == "dead_letter"
    assert calls == []


def test_active_lease_cannot_be_stolen(authenticated_client, monkeypatch):
    calls = []
    monkeypatch.setattr(webhooks, "receive_inbound", lambda db, **kwargs: calls.append(kwargs))
    add_event("active", status="processing", attempts=1, lease=utcnow() + timedelta(seconds=60))
    assert webhooks.process_pending_events() == 0
    assert calls == []


def test_blocked_sender_does_not_starve_another_customer(authenticated_client, monkeypatch):
    calls = []
    monkeypatch.setattr(webhooks, "receive_inbound", lambda db, **kwargs: calls.append(kwargs["external_id"]))
    add_event("backoff", status="failed", attempts=1, due=utcnow() + timedelta(seconds=60))
    add_event("behind-backoff")
    add_event("other-customer", sender="another-sender")
    assert webhooks.process_pending_events(limit=1) == 1
    assert calls == ["other-customer"]


def test_held_delivery_does_not_block_later_message_for_human_owner(
    authenticated_client, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        webhooks,
        "receive_inbound",
        lambda db, **kwargs: calls.append(kwargs["external_id"]),
    )
    add_event("held-delivery", status="held")
    add_event("later-message")

    assert webhooks.process_pending_events() == 1
    assert calls == ["later-message"]


def test_old_event_cannot_be_replayed_after_newer_sender_event_was_processed(
    authenticated_client,
):
    old_event_id = add_event("old-dead-letter", status="dead_letter")
    add_event("newer-processed", status="processed")

    response = authenticated_client.post(
        f"/api/webhook-events/{old_event_id}/retry"
    )

    assert response.status_code == 409
