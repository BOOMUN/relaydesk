from __future__ import annotations

import hashlib
import json
import logging
from datetime import timedelta
from threading import Event, Thread
from uuid import uuid4
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from sqlalchemy import and_, exists, or_, select, update
from sqlalchemy.orm import Session, aliased
from sqlalchemy.exc import IntegrityError

from ..channels import (
    ensure_default_channel_account,
    find_webhook_account,
    provider_for_account,
)
from ..channels.types import ChannelEvent
from ..config import settings
from ..database import SessionLocal, get_db
from ..dependencies import require_roles
from ..models import (
    AuditLog,
    ChannelAccount,
    ChannelWebhookEvent,
    Conversation,
    ConversationStatus,
    Message,
    Tenant,
    User,
    UserRole,
    utcnow,
)
from ..services.conversations import receive_inbound
from ..services.delivery import record_delivery_receipt
from ..services.action_messaging import OutboundDeliveryNeedsReview
from ..services.webhook_lease import (
    WebhookLeaseLostError,
    assert_active_webhook_lease,
    webhook_lease_scope,
)
from ..services.realtime import publish_inbox_updated
from ..services.conversation_sessions import mark_context_session_paused


router = APIRouter(tags=["webhooks"])
logger = logging.getLogger(__name__)


@router.get("/api/webhooks/whatsapp", response_class=PlainTextResponse)
def verify_webhook(
    mode: str = Query(alias="hub.mode"),
    token: str = Query(alias="hub.verify_token"),
    challenge: str = Query(alias="hub.challenge"),
):
    if mode != "subscribe" or token != settings.meta_verify_token:
        raise HTTPException(status_code=403, detail="Webhook verification failed")
    return challenge


def _meta_account_keys(payload: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for entry in payload.get("entry", []):
        if not isinstance(entry, dict):
            continue
        for change in entry.get("changes", []):
            value = change.get("value") if isinstance(change, dict) else None
            metadata = value.get("metadata") if isinstance(value, dict) else None
            key = str((metadata or {}).get("phone_number_id") or "").strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def _single_nonproduction_account(db, provider: str) -> ChannelAccount | None:
    if settings.environment == "production":
        return None
    matches = db.scalars(
        select(ChannelAccount)
        .where(ChannelAccount.is_active.is_(True))
        .order_by(ChannelAccount.id)
        .limit(2)
    ).all()
    if len(matches) != 1:
        return None
    account = matches[0]
    if settings.whatsapp_provider == provider and account.provider != provider:
        account = ensure_default_channel_account(db, account.tenant_id)
        db.commit()
    return account


def _resolve_account(db, provider: str, account_key: str) -> ChannelAccount | None:
    account = find_webhook_account(db, provider, account_key) if account_key else None
    return account or _single_nonproduction_account(db, provider)


def _parse_payload(raw_body: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid webhook payload")
    return payload


def _event_payload(event: ChannelEvent) -> dict[str, Any]:
    return {
        "sender_id": event.sender_id,
        "sender_address": event.sender_address,
        "display_name": event.display_name,
        "body": event.body,
        "content_type": event.content_type,
        "delivery_status": event.delivery_status,
        "occurred_at": event.occurred_at,
        "provider_payload": event.payload,
    }


def _persist_event(db, account: ChannelAccount, event: ChannelEvent) -> tuple[int, bool]:
    existing = db.scalar(
        select(ChannelWebhookEvent).where(
            ChannelWebhookEvent.provider == event.provider,
            ChannelWebhookEvent.account_key == event.account_key,
            ChannelWebhookEvent.event_key == event.event_key,
        )
    )
    if existing is not None:
        # Provider redelivery must not reset the retry budget or bypass backoff.
        return existing.id, existing.status == "received"

    payload_json = _event_payload(event)
    payload_hash = hashlib.sha256(
        json.dumps(
            payload_json,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    record = ChannelWebhookEvent(
        tenant_id=account.tenant_id,
        channel_account_id=account.id,
        provider=event.provider,
        account_key=event.account_key,
        event_key=event.event_key,
        event_type=event.event_type,
        external_message_id=event.external_message_id,
        payload_hash=payload_hash,
        payload_json=payload_json,
        max_attempts=settings.webhook_max_attempts,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.scalar(
            select(ChannelWebhookEvent).where(
                ChannelWebhookEvent.provider == event.provider,
                ChannelWebhookEvent.account_key == event.account_key,
                ChannelWebhookEvent.event_key == event.event_key,
            )
        )
        if existing is None:
            raise
        return existing.id, False
    db.refresh(record)
    return record.id, True


def _processable_event(now):
    return or_(
        and_(ChannelWebhookEvent.status.in_(["received", "failed"]),
             or_(ChannelWebhookEvent.next_attempt_at.is_(None), ChannelWebhookEvent.next_attempt_at <= now)),
        and_(ChannelWebhookEvent.status == "processing",
             or_(ChannelWebhookEvent.lease_until.is_(None), ChannelWebhookEvent.lease_until <= now)),
    )


def _renew_event_lease(event_id: int, lock_token: str, stop: Event) -> None:
    interval = max(5, min(30, settings.webhook_lease_seconds // 3))
    while not stop.wait(interval):
        try:
            with SessionLocal() as db:
                renewed = db.execute(
                    update(ChannelWebhookEvent)
                    .where(
                        ChannelWebhookEvent.id == event_id,
                        ChannelWebhookEvent.status == "processing",
                        ChannelWebhookEvent.lock_token == lock_token,
                    )
                    .values(
                        lease_until=utcnow()
                        + timedelta(seconds=settings.webhook_lease_seconds)
                    )
                    .execution_options(synchronize_session=False)
                )
                db.commit()
                if renewed.rowcount != 1:
                    return
        except Exception:
            logger.warning("Webhook lease renewal failed event_id=%s", event_id)


def _process_event(event_id: int) -> bool:
    lock_token = uuid4().hex
    now = utcnow()
    with SessionLocal() as db:
        previous = aliased(ChannelWebhookEvent)
        # The oldest unfinished event for each sender owns that sender's turn.
        # This predicate is part of the atomic claim, so two workers cannot
        # process adjacent messages from one customer concurrently.
        older_pending = exists(select(previous.id).where(
            previous.id < ChannelWebhookEvent.id,
            previous.provider == ChannelWebhookEvent.provider,
            previous.account_key == ChannelWebhookEvent.account_key,
            previous.payload_json["sender_id"].as_string() == ChannelWebhookEvent.payload_json["sender_id"].as_string(),
            previous.status.in_(["received", "processing", "failed"]),
        ))
        claimed = db.execute(
            update(ChannelWebhookEvent)
            .where(
                ChannelWebhookEvent.id == event_id,
                _processable_event(now),
                ChannelWebhookEvent.attempt_count < ChannelWebhookEvent.max_attempts,
                ~older_pending,
            )
            .values(
                status="processing",
                attempt_count=ChannelWebhookEvent.attempt_count + 1,
                failure_reason=None,
                lease_until=now + timedelta(seconds=settings.webhook_lease_seconds),
                lock_token=lock_token,
                next_attempt_at=None,
            )
            .execution_options(synchronize_session=False)
        )
        db.commit()
        if claimed.rowcount != 1:
            return False
        record = db.get(ChannelWebhookEvent, event_id)
        lease_stop = Event()
        lease_thread = Thread(
            target=_renew_event_lease,
            args=(event_id, lock_token, lease_stop),
            name=f"webhook-lease-{event_id}",
            daemon=True,
        )
        lease_thread.start()
        try:
            with webhook_lease_scope(event_id, lock_token):
                assert_active_webhook_lease(db)
                if record is None or record.tenant_id is None or record.channel_account_id is None:
                    raise ValueError("Inbound event has no valid tenant/account")
                payload = dict(record.payload_json or {})
                if record.event_type == "status":
                    if record.external_message_id and payload.get("delivery_status") is not None:
                        assert_active_webhook_lease(db)
                        record_delivery_receipt(
                            db,
                            record.external_message_id,
                            payload["delivery_status"],
                        )
                else:
                    sender_id = str(payload.get("sender_id") or "").strip()
                    if not sender_id:
                        raise ValueError("Inbound webhook message has no sender ID")
                    provider_metadata = dict(
                        (payload.get("provider_payload") or {}).get(
                            "_agentdesk_provider_metadata"
                        )
                        or {}
                    )
                    receive_inbound(
                        db,
                        tenant_id=record.tenant_id,
                        wa_id=sender_id,
                        phone=f"+{sender_id}" if sender_id.isdigit() else sender_id,
                        display_name=str(payload.get("display_name") or "WhatsApp customer"),
                        body=str(payload.get("body") or ""),
                        external_id=record.external_message_id,
                        content_type=str(payload.get("content_type") or "text"),
                        evolution_recipient_jid=provider_metadata.get("recipient_jid"),
                        channel_account_id=record.channel_account_id,
                        provider=record.provider,
                        sender_address=str(payload.get("sender_address") or sender_id),
                        provider_metadata=provider_metadata,
                    )
                assert_active_webhook_lease(db)
                completed = db.execute(update(ChannelWebhookEvent).where(
                    ChannelWebhookEvent.id == event_id,
                    ChannelWebhookEvent.status == "processing",
                    ChannelWebhookEvent.lock_token == lock_token,
                ).values(status="processed", processed_at=utcnow(), lease_until=None,
                         lock_token=None, error_code=None, failure_reason=None))
                if completed.rowcount != 1:
                    db.rollback()
                    raise WebhookLeaseLostError("Webhook lease was lost before completion")
                db.commit()
        except Exception as exc:
            db.rollback()
            record = db.get(ChannelWebhookEvent, event_id)
            if record is not None and record.lock_token == lock_token:
                needs_review = isinstance(exc, OutboundDeliveryNeedsReview)
                exhausted = (
                    record.attempt_count >= record.max_attempts
                    or isinstance(exc, ValueError)
                )
                delay = min(300, settings.webhook_retry_base_seconds * 2 ** min(record.attempt_count - 1, 8))
                error_code = (
                    exc.error_code
                    if isinstance(exc, OutboundDeliveryNeedsReview)
                    else type(exc).__name__
                )
                db.execute(update(ChannelWebhookEvent).where(
                    ChannelWebhookEvent.id == event_id, ChannelWebhookEvent.lock_token == lock_token,
                ).values(status="held" if needs_review else ("dead_letter" if exhausted else "failed"),
                         failure_reason=type(exc).__name__, error_code=error_code,
                         next_attempt_at=None if (needs_review or exhausted) else utcnow() + timedelta(seconds=delay),
                         lease_until=None, lock_token=None))
                db.commit()
                if needs_review and record.tenant_id is not None:
                    inbound = db.scalar(
                        select(Message).where(
                            Message.tenant_id == record.tenant_id,
                            Message.external_id == record.external_message_id,
                        )
                    )
                    conversation = (
                        db.get(Conversation, inbound.conversation_id)
                        if inbound is not None
                        else None
                    )
                    if conversation is not None:
                        conversation.ai_enabled = False
                        conversation.ai_route = "handoff"
                        conversation.status = ConversationStatus.PENDING.value
                        conversation.priority = "high"
                        conversation.updated_at = utcnow()
                        mark_context_session_paused(
                            db, conversation, reason="outbound_delivery_review"
                        )
                        db.add(
                            AuditLog(
                                tenant_id=record.tenant_id,
                                action="webhook.outbound_delivery_review_required",
                                entity_type="conversation",
                                entity_id=str(conversation.id),
                                details={"event_id": event_id, "error_code": error_code},
                            )
                        )
                        db.commit()
                    publish_inbox_updated(
                        record.tenant_id,
                        activity="state",
                        conversation_id=inbound.conversation_id if inbound else None,
                    )
            logger.warning("Webhook processing failed event_id=%s error_type=%s", event_id, type(exc).__name__)
        finally:
            lease_stop.set()
            lease_thread.join(timeout=1)
        return True


def process_pending_events(*, limit: int = 50) -> int:
    now = utcnow()
    previous = aliased(ChannelWebhookEvent)
    older_pending = exists(select(previous.id).where(
        previous.id < ChannelWebhookEvent.id,
        previous.provider == ChannelWebhookEvent.provider,
        previous.account_key == ChannelWebhookEvent.account_key,
        previous.payload_json["sender_id"].as_string() == ChannelWebhookEvent.payload_json["sender_id"].as_string(),
        previous.status.in_(["received", "processing", "failed"]),
    ))
    with SessionLocal() as db:
        db.execute(update(ChannelWebhookEvent).where(
            _processable_event(now),
            ChannelWebhookEvent.attempt_count >= ChannelWebhookEvent.max_attempts,
        ).values(status="dead_letter", error_code="retry_budget_exhausted", lease_until=None, lock_token=None))
        db.commit()
        event_ids = list(db.scalars(select(ChannelWebhookEvent.id).where(
            _processable_event(now),
            ChannelWebhookEvent.attempt_count < ChannelWebhookEvent.max_attempts,
            ~older_pending,
        ).order_by(ChannelWebhookEvent.id).limit(max(1, min(limit, 500)))))
    return sum(_process_event(event_id) for event_id in event_ids)


@router.get("/api/webhook-events")
def list_webhook_events(db: Session = Depends(get_db), user: User = Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))):
    records = db.scalars(select(ChannelWebhookEvent).where(
        ChannelWebhookEvent.tenant_id == user.tenant_id,
        ChannelWebhookEvent.status.in_(["held", "dead_letter", "failed", "processing", "received"]),
    ).order_by(ChannelWebhookEvent.id.desc()).limit(100))
    return [{"id": row.id, "status": row.status, "attempt_count": row.attempt_count,
             "error_code": row.error_code, "failure_reason": row.failure_reason,
             "received_at": row.received_at,
             "next_attempt_at": row.next_attempt_at} for row in records]


@router.post("/api/webhook-events/{event_id}/retry")
def retry_webhook_event(event_id: int, db: Session = Depends(get_db), user: User = Depends(require_roles(UserRole.ADMIN))):
    record = db.get(ChannelWebhookEvent, event_id)
    if record is None or record.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="Event not found")
    if record.status not in {"held", "dead_letter", "failed"}:
        raise HTTPException(status_code=409, detail="Event is not eligible for retry")
    sender_id = str((record.payload_json or {}).get("sender_id") or "").strip()
    if sender_id:
        newer_processed = db.scalar(
            select(ChannelWebhookEvent.id).where(
                ChannelWebhookEvent.id > record.id,
                ChannelWebhookEvent.provider == record.provider,
                ChannelWebhookEvent.account_key == record.account_key,
                ChannelWebhookEvent.status == "processed",
                ChannelWebhookEvent.payload_json["sender_id"].as_string() == sender_id,
            ).limit(1)
        )
        if newer_processed is not None:
            raise HTTPException(
                status_code=409,
                detail="A newer event for this sender was already processed",
            )
    record.status = "received"
    record.attempt_count = 0
    record.next_attempt_at = None
    record.error_code = None
    record.lease_until = None
    record.lock_token = None
    db.commit()
    return {"queued": True, "event_id": record.id}


def _accept_events(
    db,
    provider: str,
    raw_body: bytes,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> list[int]:
    initial_key = (
        (_meta_account_keys(payload) or [""])[0]
        if provider == "meta"
        else str(payload.get("instance") or "").strip()
    )
    initial_account = _resolve_account(db, provider, initial_key)
    if initial_account is None:
        raise HTTPException(status_code=404, detail="Unknown or ambiguous channel account")
    verifier = provider_for_account(initial_account)
    # Non-production compatibility accounts can be demo-backed, but webhook
    # parsing and verification must still use the requested provider.
    if verifier.provider_name != provider:
        account_provider = initial_account.provider
        initial_account.provider = provider
        try:
            verifier = provider_for_account(initial_account)
        finally:
            initial_account.provider = account_provider
    if not verifier.verify_webhook(raw_body, headers):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    resolved_events: list[tuple[ChannelEvent, ChannelAccount]] = []
    for event in verifier.parse_webhook(payload):
        account = _resolve_account(db, provider, event.account_key)
        if account is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown or ambiguous channel account: {event.account_key}",
            )
        resolved_events.append((event, account))

    accepted: list[int] = []
    for event, account in resolved_events:
        event_id, should_process = _persist_event(db, account, event)
        if should_process:
            accepted.append(event_id)
    return accepted


@router.post("/api/webhooks/whatsapp")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    raw_body = await request.body()
    payload = _parse_payload(raw_body)
    with SessionLocal() as db:
        event_ids = _accept_events(
            db,
            "meta",
            raw_body,
            {key.casefold(): value for key, value in request.headers.items()},
            payload,
        )
    if settings.webhook_processing_mode == "inline":
        for event_id in event_ids:
            background_tasks.add_task(_process_event, event_id)
    return {"received": True, "accepted_events": len(event_ids)}


@router.post("/api/webhooks/evolution")
async def receive_evolution_webhook(
    request: Request, background_tasks: BackgroundTasks
):
    raw_body = await request.body()
    payload = _parse_payload(raw_body)
    with SessionLocal() as db:
        event_ids = _accept_events(
            db,
            "evolution",
            raw_body,
            {key.casefold(): value for key, value in request.headers.items()},
            payload,
        )
    if settings.webhook_processing_mode == "inline":
        for event_id in event_ids:
            background_tasks.add_task(_process_event, event_id)
    return {"received": True, "accepted_events": len(event_ids)}
