from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session, selectinload

from ..actions import ActionContext, propose_action
from ..config import settings
from ..models import (
    AuditLog,
    ActionExecution,
    ActionStatus,
    ChannelContactIdentity,
    Contact,
    Conversation,
    ConversationStatus,
    Message,
    MessageDeliveryAttempt,
    MessageDirection,
    MessageSender,
    Team,
    User,
    utcnow,
)
from ..channels import ensure_default_channel_account, get_channel_provider
from ..contact_attributes import EVOLUTION_RECIPIENT_JID_KEY
from ..schemas import ContactSummary, ConversationDetail, ConversationSummary, MessageResponse
from . import ai_engine
from .ai_engine import (
    AI_OUTBOUND_LANGUAGE,
    AgentResult,
    normalize_outbound_text,
)
from .action_messaging import OutboundDeliveryNeedsReview, send_text_action
from .conversation_sessions import (
    CONTEXT_SESSION_ID_KEY,
    latest_context_session_id,
    mark_context_session_closed,
    prepare_inbound_context,
)
from .realtime import publish_inbox_updated
from .delivery import (
    reconcile_delivery_receipts,
    record_delivery_attempt,
    record_delivery_receipt,
)
from .webhook_lease import assert_active_webhook_lease


@dataclass(slots=True)
class InboundResult:
    conversation: Conversation
    agent_result: AgentResult | None


class DeliveryConflictError(Exception):
    """The requested retry/reconciliation is unsafe for the message state."""


_CUSTOMER_SOURCE_SECTION = re.compile(
    r"\r?\n\r?\n(?:Sources|参考来源|參考來源)[ \t]*\r?\n[\s\S]*?"
    r"(?=\r?\n————————————(?:\r?\n|$)|\Z)",
    re.IGNORECASE,
)
def _without_customer_source_section(value: str) -> str:
    """Keep citations in message metadata, never in customer-visible text."""

    return _CUSTOMER_SOURCE_SECTION.sub("", value).rstrip()


def _recent_history(
    db: Session,
    tenant_id: int,
    conversation_id: int,
    current_message_id: int,
) -> tuple[list[dict[str, str]], str | None]:
    """Return active-session history and the last AI reply language."""

    current_message = db.get(Message, current_message_id)
    session_id = str(
        ((current_message.metadata_json or {}) if current_message else {}).get(
            CONTEXT_SESSION_ID_KEY
        )
        or ""
    )
    recent = list(
        reversed(
            db.scalars(
                select(Message)
                .where(
                    Message.tenant_id == tenant_id,
                    Message.conversation_id == conversation_id,
                    Message.id < current_message_id,
                    Message.direction != MessageDirection.INTERNAL.value,
                )
                .order_by(Message.created_at.desc(), Message.id.desc())
                .limit(min(settings.ai_context_max_messages * 3, 600))
            ).all()
        )
    )
    visible = [
        item
        for item in recent
        if item.delivery_status != "failed"
        and (
            not session_id
            or str((item.metadata_json or {}).get(CONTEXT_SESSION_ID_KEY) or "") == session_id
        )
    ]
    history: list[dict[str, str]] = []
    for item in visible[-settings.ai_context_max_messages :]:
        role = "user" if item.sender_type == MessageSender.CUSTOMER.value else "assistant"
        history.append({"role": role, "content": item.body[:4000]})
    while history and sum(len(item["content"]) for item in history) > settings.ai_context_max_characters:
        history.pop(0)

    language = None
    if visible and visible[-1].sender_type == MessageSender.AI.value:
        stored = str((visible[-1].metadata_json or {}).get("language") or "").strip()
        if stored in {"zh-CN", "zh-TW", "en"}:
            language = stored
    return history, language


def load_conversation(db: Session, tenant_id: int, conversation_id: int) -> Conversation | None:
    conversation = db.scalar(
        select(Conversation)
        .options(
            selectinload(Conversation.contact),
            selectinload(Conversation.messages),
            selectinload(Conversation.assigned_team),
            selectinload(Conversation.assigned_user),
        )
        .where(Conversation.id == conversation_id, Conversation.tenant_id == tenant_id)
        .execution_options(populate_existing=True)
    )
    if conversation is not None:
        reconcile_delivery_receipts(db, conversation.messages)
    return conversation


def serialize_conversation(conversation: Conversation, detail: bool = False):
    last = next(
        (
            item
            for item in reversed(conversation.messages)
            if item.direction != MessageDirection.INTERNAL.value
        ),
        None,
    )
    values = {
        "id": conversation.id,
        "contact": ContactSummary.model_validate(conversation.contact),
        "status": conversation.status,
        "priority": conversation.priority,
        "subject": conversation.subject,
        "assigned_team_id": conversation.assigned_team_id,
        "assigned_user_id": conversation.assigned_user_id,
        "assigned_team": conversation.assigned_team.name if conversation.assigned_team else None,
        "assigned_user": conversation.assigned_user.name if conversation.assigned_user else None,
        "ai_enabled": conversation.ai_enabled,
        "ai_route": conversation.ai_route,
        "unread_count": conversation.unread_count,
        "last_message": last.body if last else "",
        "last_message_sender": last.sender_type if last else None,
        "last_message_at": conversation.last_message_at,
        "service_window_expires_at": conversation.service_window_expires_at,
    }
    if detail:
        return ConversationDetail(
            **values,
            messages=[MessageResponse.model_validate(item) for item in conversation.messages],
        )
    return ConversationSummary(**values)


def receive_inbound(
    db: Session,
    *,
    tenant_id: int,
    wa_id: str,
    phone: str,
    display_name: str,
    body: str,
    external_id: str | None = None,
    content_type: str = "text",
    evolution_recipient_jid: str | None = None,
    channel_account_id: int | None = None,
    provider: str | None = None,
    sender_address: str | None = None,
    provider_metadata: dict | None = None,
) -> InboundResult:
    account = ensure_default_channel_account(db, tenant_id) if channel_account_id is None else None
    if account is not None:
        channel_account_id = account.id
        provider = provider or account.provider
    if external_id:
        existing = db.scalar(
            select(Message).where(Message.tenant_id == tenant_id, Message.external_id == external_id)
        )
        if existing:
            conversation = load_conversation(db, tenant_id, existing.conversation_id)
            assert conversation is not None
            metadata = dict(existing.metadata_json or {})
            agent_result = None
            if (
                existing.direction == MessageDirection.INBOUND.value
                and metadata.get("ai_processing_expected")
                and metadata.get("ai_processing_state") != "completed"
            ):
                agent_result = _process_persisted_inbound(
                    db, conversation, conversation.contact, existing
                )
                db.expire(conversation, ["messages"])
                conversation = load_conversation(db, tenant_id, existing.conversation_id)
                assert conversation is not None
            return InboundResult(conversation=conversation, agent_result=agent_result)

    contact = db.scalar(
        select(Contact).where(Contact.tenant_id == tenant_id, Contact.wa_id == wa_id)
    )
    if contact is None:
        custom_attributes = {}
        if evolution_recipient_jid:
            custom_attributes[EVOLUTION_RECIPIENT_JID_KEY] = evolution_recipient_jid
        contact = Contact(
            tenant_id=tenant_id,
            wa_id=wa_id,
            phone=phone,
            display_name=display_name or "WhatsApp customer",
            custom_attributes=custom_attributes,
        )
        db.add(contact)
        db.flush()
    elif display_name and contact.display_name != display_name:
        contact.display_name = display_name
    if evolution_recipient_jid:
        attributes = dict(contact.custom_attributes or {})
        if attributes.get(EVOLUTION_RECIPIENT_JID_KEY) != evolution_recipient_jid:
            attributes[EVOLUTION_RECIPIENT_JID_KEY] = evolution_recipient_jid
            contact.custom_attributes = attributes

    if channel_account_id is not None:
        identity = db.scalar(
            select(ChannelContactIdentity).where(
                ChannelContactIdentity.channel_account_id == channel_account_id,
                ChannelContactIdentity.external_user_id == wa_id,
            )
        )
        identity_address = sender_address or evolution_recipient_jid or wa_id
        if identity is None:
            identity = ChannelContactIdentity(
                tenant_id=tenant_id,
                contact_id=contact.id,
                channel_account_id=channel_account_id,
                external_user_id=wa_id,
                address=identity_address,
                provider_metadata=dict(provider_metadata or {}),
            )
            db.add(identity)
        else:
            identity.contact_id = contact.id
            identity.address = identity_address
            identity.provider_metadata = {
                **dict(identity.provider_metadata or {}),
                **dict(provider_metadata or {}),
            }
            identity.updated_at = utcnow()

    # Persist the latest detected language for staff visibility only. The
    # Agent always derives its reply language from the current message and
    # never treats this contact field as an instruction.
    detected_language = ai_engine.detect_language(body) if content_type == "text" else None
    if detected_language in {"zh-CN", "zh-TW", "en"}:
        contact.language = detected_language

    conversation_query = select(Conversation).where(
        Conversation.tenant_id == tenant_id,
        Conversation.contact_id == contact.id,
    )
    if channel_account_id is not None:
        conversation_query = conversation_query.where(
            Conversation.channel_account_id == channel_account_id
        )
    conversation = db.scalar(
        conversation_query
        .order_by(Conversation.updated_at.desc())
    )
    force_new_context = conversation is None
    if conversation is None:
        default_team = db.scalar(
            select(Team).where(Team.tenant_id == tenant_id, Team.is_default.is_(True))
        )
        conversation = Conversation(
            tenant_id=tenant_id,
            contact_id=contact.id,
            channel_account_id=channel_account_id,
            subject=body[:120] or "WhatsApp message",
            assigned_team_id=default_team.id if default_team else None,
        )
        db.add(conversation)
        db.flush()
    elif conversation.archived_at is not None:
        force_new_context = True
        conversation.archived_at = None
        conversation.status = ConversationStatus.OPEN.value
        db.add(
            AuditLog(
                tenant_id=tenant_id,
                user_id=None,
                action="conversation.reopened",
                entity_type="conversation",
                entity_id=str(conversation.id),
                details={"reason": "new_inbound_after_archive"},
            )
        )
    elif conversation.status in {ConversationStatus.SOLVED.value, ConversationStatus.EXPIRED.value}:
        force_new_context = True
        conversation.status = ConversationStatus.OPEN.value

    now = utcnow()
    context_metadata = (
        prepare_inbound_context(
            db,
            conversation,
            now=now,
            force_new=force_new_context,
        )
        if conversation.ai_enabled and not contact.is_blocked
        else {}
    )
    inbound = Message(
        tenant_id=tenant_id,
        conversation_id=conversation.id,
        channel_account_id=channel_account_id,
        provider=provider,
        external_id=external_id or f"local-in-{uuid4().hex}",
        direction=MessageDirection.INBOUND.value,
        sender_type=MessageSender.CUSTOMER.value,
        sender_name=contact.display_name,
        content_type=content_type,
        body=body,
        metadata_json={
            **context_metadata,
            "detected_language": detected_language,
            "ai_processing_expected": bool(conversation.ai_enabled and not contact.is_blocked),
            "ai_processing_state": "pending" if conversation.ai_enabled and not contact.is_blocked else "completed",
        },
        created_at=now,
    )
    db.add(inbound)
    # A handoff is a durable human-work queue item. Further customer messages
    # must not silently remove it from the pending queue while AI is paused.
    is_pending_handoff = (
        conversation.status == ConversationStatus.PENDING.value
        and conversation.ai_route == "handoff"
        and not conversation.ai_enabled
    )
    if not is_pending_handoff:
        conversation.status = ConversationStatus.OPEN.value
    conversation.unread_count += 1
    conversation.last_message_at = now
    conversation.service_window_expires_at = now + timedelta(hours=24)
    conversation.updated_at = now
    db.commit()

    agent_result = _process_persisted_inbound(db, conversation, contact, inbound)
    loaded = load_conversation(db, tenant_id, conversation.id)
    assert loaded is not None
    publish_inbox_updated(
        tenant_id,
        activity="message",
        conversation_id=conversation.id,
        sender_type=MessageSender.CUSTOMER.value,
    )
    return InboundResult(conversation=loaded, agent_result=agent_result)


def _process_persisted_inbound(
    db: Session, conversation: Conversation, contact: Contact, inbound: Message,
) -> AgentResult | None:
    """Resume committed input and a saved reply plan after worker interruption."""
    metadata = dict(inbound.metadata_json or {})
    if metadata.get("ai_processing_state") == "completed":
        return None
    if _reply_superseded_by_staff(db, conversation, contact, inbound.id):
        _complete_inbound(db, inbound)
        return None
    plan = metadata.get("ai_reply_plan")
    if isinstance(plan, dict):
        allowed = {item.name for item in fields(AgentResult)}
        result = AgentResult(**{key: value for key, value in plan.items() if key in allowed})
        _store_agent_result(db, conversation, contact, result, source_message_id=inbound.id)
        _complete_inbound(db, inbound)
        return result
    tenant_id, body, content_type = conversation.tenant_id, inbound.body, inbound.content_type
    agent_result = None
    if conversation.ai_enabled and not contact.is_blocked and content_type == "text":
        history, preferred_language = _recent_history(db, tenant_id, conversation.id, inbound.id)
        agent_result = ai_engine.run(
            db,
            tenant_id=tenant_id,
            conversation_id=conversation.id,
            customer_name=contact.display_name,
            customer_phone=contact.phone,
            message=body,
            history=history,
            preferred_language=preferred_language,
            session_id=str((inbound.metadata_json or {}).get(CONTEXT_SESSION_ID_KEY) or "") or None,
        )
        _store_agent_result(
            db,
            conversation,
            contact,
            agent_result,
            source_message_id=inbound.id,
        )
    elif conversation.ai_enabled and not contact.is_blocked and content_type != "text":
        agent_result = AgentResult(
            route="handoff",
            answer="我已收到媒體訊息，並轉交人工客服繼續處理。",
            handoff=True,
            sources=[],
            language=AI_OUTBOUND_LANGUAGE,
        )
        _store_agent_result(
            db,
            conversation,
            contact,
            agent_result,
            source_message_id=inbound.id,
        )

    _complete_inbound(db, inbound)
    return agent_result


def _complete_inbound(db: Session, inbound: Message) -> None:
    assert_active_webhook_lease(db)
    metadata = dict(inbound.metadata_json or {})
    metadata["ai_processing_state"] = "completed"
    metadata["ai_processing_completed_at"] = utcnow().isoformat()
    metadata.pop("ai_reply_plan", None)
    inbound.metadata_json = metadata
    db.commit()


def _reply_superseded_by_staff(
    db: Session, conversation: Conversation, contact: Contact, source_message_id: int,
) -> bool:
    db.refresh(conversation, ["ai_enabled"])
    db.refresh(contact, ["is_blocked"])
    staff_answer = db.scalar(select(Message.id).where(
        Message.tenant_id == conversation.tenant_id,
        Message.conversation_id == conversation.id,
        Message.id > source_message_id,
        Message.sender_type == MessageSender.AGENT.value,
        Message.direction == MessageDirection.OUTBOUND.value,
        Message.delivery_status != "failed",
    ).limit(1))
    own_handoff = db.scalar(select(ActionExecution.id).where(
        ActionExecution.tenant_id == conversation.tenant_id,
        ActionExecution.source_message_id == source_message_id,
        ActionExecution.action_name == "conversation.handoff",
        ActionExecution.status == ActionStatus.SUCCEEDED.value,
    ).limit(1)) if not conversation.ai_enabled else None
    superseded = bool(contact.is_blocked or staff_answer or (not conversation.ai_enabled and not own_handoff))
    if superseded:
        source = db.get(Message, source_message_id)
        if source:
            source.metadata_json = {**dict(source.metadata_json or {}), "ai_processing_skip_reason": "human_ownership_or_blocked"}
            db.commit()
    return superseded


def _store_agent_result(
    db: Session,
    conversation: Conversation,
    contact: Contact,
    result: AgentResult,
    *,
    source_message_id: int,
) -> None:
    if _reply_superseded_by_staff(db, conversation, contact, source_message_id):
        return
    context_session_id = latest_context_session_id(db, conversation.id)
    source_message = db.get(Message, source_message_id)
    language = result.language or AI_OUTBOUND_LANGUAGE
    raw_parts = [
        cleaned
        for part in (result.reply_parts or [result.answer])
        if (cleaned := _without_customer_source_section(str(part).strip()))
    ]
    safety_reason: str | None = None
    normalized_sources = [
        {
            **source,
            "title": normalize_outbound_text(
                str(source.get("title", "")), language=language
            ),
        }
        for source in result.sources
    ]
    parts = [
        normalize_outbound_text(str(part), language=language)
        for part in raw_parts
    ]
    # Commit the complete plan before the first side effect. A lease recovery
    # reuses this answer and the same action keys instead of calling the model.
    if source_message is not None and not (source_message.metadata_json or {}).get("ai_reply_plan"):
        source_message.metadata_json = {
            **dict(source_message.metadata_json or {}),
            "ai_reply_plan": asdict(result),
            "ai_processing_state": "reply_planned",
        }
        db.commit()
    if result.handoff:
        proposals = result.action_proposals or [
            {
                "name": "conversation.handoff",
                "arguments": {"reason": safety_reason or result.route or "agent_handoff"},
            }
        ]
        for proposal_index, proposal in enumerate(proposals):
            if proposal.get("name") != "conversation.handoff":
                raise RuntimeError("The AI proposed an unapproved state-changing action")
            supplied = proposal.get("arguments")
            arguments = dict(supplied) if isinstance(supplied, dict) else {}
            # Conversation ownership is supplied by trusted orchestration, not
            # accepted from model-generated arguments.
            arguments["conversation_id"] = conversation.id
            arguments["reason"] = str(
                arguments.get("reason") or safety_reason or result.route or "agent_handoff"
            )[:500]
            handoff = propose_action(
                db,
                ActionContext.for_model(
                    conversation.tenant_id,
                    source_message_id=source_message_id,
                ),
                "conversation.handoff",
                arguments,
                idempotency_key=f"handoff:{source_message_id}:{proposal_index + 1}",
            )
            if handoff.status != ActionStatus.SUCCEEDED.value:
                raise RuntimeError(
                    f"Human handoff action failed: {handoff.error_code or handoff.status}"
                )
    ai_message_ids: list[int] = []
    for index, body in enumerate(parts):
        if _reply_superseded_by_staff(db, conversation, contact, source_message_id):
            break
        message_metadata = {
            "source_message_id": source_message_id,
            "reply_group_id": f"ai-reply:{source_message_id}",
            "dialogue_state": result.dialogue_state,
            "model_diagnostics": result.model_diagnostics,
            "route": result.route,
            "reason": result.reason,
            "sources": normalized_sources,
            "part_index": index + 1,
            "part_count": len(parts),
            "awaiting_input": result.awaiting_input,
            "context_query": result.context_query,
            "language": result.language or AI_OUTBOUND_LANGUAGE,
            "safety_handoff_reason": safety_reason,
            CONTEXT_SESSION_ID_KEY: context_session_id,
            "context_closed": False,
            "context_paused": result.handoff,
            "agent_profile_version_id": result.agent_profile_version_id,
        }
        # Keep the legacy metadata shape for replies without a quote while
        # persisting the deterministic period whenever one was calculated.
        if result.rental_period is not None:
            message_metadata["rental_period"] = result.rental_period
        existing_part = db.scalar(select(Message).where(
            Message.tenant_id == conversation.tenant_id,
            Message.conversation_id == conversation.id,
            Message.sender_type == MessageSender.AI.value,
            Message.metadata_json["source_message_id"].as_integer() == source_message_id,
            Message.metadata_json["part_index"].as_integer() == index + 1,
        ))
        if existing_part is not None:
            # A failed/uncertain delivery keeps its existing bubble for review;
            # recovery never sends an already recorded part a second time.
            if existing_part.delivery_status == "failed":
                raise OutboundDeliveryNeedsReview(
                    str(
                        (existing_part.metadata_json or {}).get("action_error_code")
                        or "outbound_delivery_failed"
                    )
                )
            ai_message_ids.append(existing_part.id)
            continue
        ai_message = send_text_action(
            db,
            conversation,
            context=ActionContext.for_system(
                conversation.tenant_id,
                source_message_id=source_message_id,
            ),
            body=body,
            sender_type=MessageSender.AI.value,
            sender_name="RelayDesk AI",
            metadata=message_metadata,
            idempotency_key=f"ai-reply:{source_message_id}:{index + 1}",
        )
        if ai_message.delivery_status == "failed":
            raise OutboundDeliveryNeedsReview(
                str(
                    (ai_message.metadata_json or {}).get("action_error_code")
                    or "outbound_delivery_failed"
                )
            )
        ai_message_ids.append(ai_message.id)
    conversation = db.get(Conversation, conversation.id)
    if conversation is not None and not result.handoff:
        conversation.ai_route = result.route
        conversation.updated_at = utcnow()
        db.commit()


def send_agent_message(
    db: Session,
    conversation: Conversation,
    user: User,
    body: str,
    *,
    internal: bool = False,
) -> Message:
    if not internal:
        context_session_id = latest_context_session_id(db, conversation.id)
        message = send_text_action(
            db,
            conversation,
            context=ActionContext.for_user(user),
            body=body,
            sender_type=MessageSender.AGENT.value,
            sender_name=user.name,
            metadata=(
                {CONTEXT_SESSION_ID_KEY: context_session_id}
                if context_session_id
                else {}
            ),
        )
        db.add(
            AuditLog(
                tenant_id=user.tenant_id,
                user_id=user.id,
                action="conversation.message_sent",
                entity_type="conversation",
                entity_id=str(conversation.id),
                details={
                    "internal": False,
                    "delivery_status": message.delivery_status,
                    "action_execution_id": (message.metadata_json or {}).get(
                        "action_execution_id"
                    ),
                },
            )
        )
        db.commit()
        db.refresh(message)
        return message
    now = utcnow()
    message = Message(
        tenant_id=conversation.tenant_id,
        conversation_id=conversation.id,
        direction=MessageDirection.INTERNAL.value,
        sender_type=MessageSender.AGENT.value,
        sender_name=user.name,
        body=body,
        delivery_status="internal",
        metadata_json={"internal": True},
        created_at=now,
    )
    db.add(message)
    conversation.assigned_user_id = user.id
    conversation.unread_count = 0
    conversation.updated_at = now
    db.add(
        AuditLog(
            tenant_id=user.tenant_id,
            user_id=user.id,
            action="conversation.note_added",
            entity_type="conversation",
            entity_id=str(conversation.id),
            details={"internal": True},
        )
    )
    db.commit()
    db.refresh(message)
    publish_inbox_updated(
        conversation.tenant_id,
        activity="state",
        conversation_id=conversation.id,
        sender_type=MessageSender.AGENT.value,
    )
    return message


def retry_failed_message(
    db: Session,
    conversation: Conversation,
    message_id: int,
    user: User,
) -> Message:
    """Retry only a definitively failed outbound message.

    Pending or sent messages are intentionally rejected because a missing
    receipt does not prove non-delivery and retrying could duplicate a customer
    message.
    """

    message = db.scalar(
        select(Message).where(
            Message.id == message_id,
            Message.tenant_id == conversation.tenant_id,
            Message.conversation_id == conversation.id,
            Message.direction == MessageDirection.OUTBOUND.value,
        )
    )
    if message is None:
        raise LookupError("Outbound message not found")
    if message.delivery_status != "failed":
        raise DeliveryConflictError("Only failed messages can be retried")
    message_metadata = dict(message.metadata_json or {})
    if (
        message_metadata.get("delivery_outcome") == "unknown"
        or message_metadata.get("manual_retry_allowed") is False
    ):
        raise DeliveryConflictError(
            "Delivery outcome is unknown; verify the provider before retrying"
        )

    _ensure_delivery_attempt(db, message)
    claimed = db.execute(
        update(Message)
        .where(Message.id == message.id, Message.delivery_status == "failed")
        .values(delivery_status="pending")
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        db.rollback()
        raise DeliveryConflictError("Message is already being retried")
    db.commit()
    db.refresh(message)

    message = send_text_action(
        db,
        conversation,
        context=ActionContext.for_user(user),
        body=(
            _without_customer_source_section(message.body)
            if message.sender_type == MessageSender.AI.value
            else message.body
        ),
        sender_type=message.sender_type,
        sender_name=message.sender_name or user.name,
        metadata=dict(message.metadata_json or {}),
        idempotency_key=f"manual-retry:{message.id}:{uuid4().hex}",
        existing_message=message,
    )
    attempt = db.scalar(
        select(MessageDeliveryAttempt)
        .where(MessageDeliveryAttempt.message_id == message.id)
        .order_by(MessageDeliveryAttempt.attempt_number.desc())
        .limit(1)
    )
    db.add(
        AuditLog(
            tenant_id=user.tenant_id,
            user_id=user.id,
            action="conversation.message_retried",
            entity_type="message",
            entity_id=str(message.id),
            details={
                "attempt_number": attempt.attempt_number if attempt else None,
                "accepted": message.delivery_status != "failed",
            },
        )
    )
    db.commit()
    db.refresh(message)
    return message


def reconcile_outbound_message(
    db: Session,
    conversation: Conversation,
    message_id: int,
    user: User,
) -> Message:
    """Fetch persisted Evolution updates when a webhook was missed or malformed."""

    provider = get_channel_provider(
        db,
        conversation.tenant_id,
        conversation.channel_account_id,
    )
    if provider.provider_name != "evolution":
        raise DeliveryConflictError("Delivery reconciliation requires Evolution")
    message = db.scalar(
        select(Message).where(
            Message.id == message_id,
            Message.tenant_id == conversation.tenant_id,
            Message.conversation_id == conversation.id,
            Message.direction == MessageDirection.OUTBOUND.value,
        )
    )
    if message is None:
        raise LookupError("Outbound message not found")
    if not message.external_id:
        raise DeliveryConflictError("Message has no provider ID to reconcile")

    _ensure_delivery_attempt(db, message)
    previous = message.delivery_status
    for status in provider.delivery_statuses(message.external_id):
        record_delivery_receipt(db, message.external_id, status)
    db.refresh(message)
    if message.delivery_status != previous:
        db.add(
            AuditLog(
                tenant_id=user.tenant_id,
                user_id=user.id,
                action="conversation.delivery_reconciled",
                entity_type="message",
                entity_id=str(message.id),
                details={"before": previous, "after": message.delivery_status},
            )
        )
        db.commit()
        db.refresh(message)
    return message


def _ensure_delivery_attempt(db: Session, message: Message) -> None:
    existing = db.scalar(
        select(MessageDeliveryAttempt.id).where(
            MessageDeliveryAttempt.message_id == message.id
        )
    )
    if existing is None:
        record_delivery_attempt(
            db,
            message,
            provider=message.provider or settings.whatsapp_provider,
            external_id=message.external_id,
            delivery_status=message.delivery_status,
        )
