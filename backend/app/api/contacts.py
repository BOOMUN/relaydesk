from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import RedirectResponse
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..actions import ActionContext, ActionExecutionError, propose_action
from ..channels import ChannelProviderError, provider_for_account
from ..contact_attributes import public_contact_attributes
from ..database import get_db
from ..dependencies import get_current_user, require_roles
from ..models import (
    ActionStatus,
    AuditLog,
    ChannelAccount,
    ChannelContactIdentity,
    Contact,
    Conversation,
    User,
    UserRole,
)
from ..schemas import ContactSummary, ContactUpdate


router = APIRouter(prefix="/api/contacts", tags=["contacts"])

_AVATAR_URL_KEY = "_agentdesk_whatsapp_avatar_url"
_AVATAR_CHECKED_AT_KEY = "_agentdesk_whatsapp_avatar_checked_at"
_AVATAR_CACHE_SECONDS = 15 * 60


def _avatar_redirect(url: str) -> RedirectResponse:
    return RedirectResponse(
        url=url,
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
        headers={
            "Cache-Control": "private, max-age=300",
            "Referrer-Policy": "no-referrer",
        },
    )


def _cached_avatar_url(metadata: dict) -> str | None:
    candidate = str(metadata.get(_AVATAR_URL_KEY) or "").strip()
    return candidate if candidate.startswith("https://") else None


def _run_contact_action(db: Session, user: User, name: str, arguments: dict) -> None:
    try:
        execution = propose_action(
            db,
            ActionContext.for_user(user),
            name,
            arguments,
        )
    except ActionExecutionError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    if execution.status != ActionStatus.SUCCEEDED.value:
        raise HTTPException(
            status_code=409,
            detail={
                "code": execution.error_code or execution.status,
                "message": execution.failure_reason or "Action failed",
                "action_execution_id": execution.id,
            },
        )


@router.get("", response_model=list[ContactSummary])
def list_contacts(
    search: str | None = Query(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    statement = select(Contact).where(Contact.tenant_id == user.tenant_id).order_by(Contact.updated_at.desc())
    if search:
        pattern = f"%{search.strip()}%"
        statement = statement.where(
            or_(Contact.display_name.ilike(pattern), Contact.phone.ilike(pattern), Contact.wa_id.ilike(pattern))
        )
    return db.scalars(statement).all()


@router.get("/{contact_id}/avatar", include_in_schema=False)
def contact_avatar(
    contact_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    contact = db.get(Contact, contact_id)
    if contact is None or contact.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="聯絡人不存在")

    row = db.execute(
        select(ChannelContactIdentity, ChannelAccount)
        .join(ChannelAccount, ChannelContactIdentity.channel_account_id == ChannelAccount.id)
        .where(
            ChannelContactIdentity.tenant_id == user.tenant_id,
            ChannelContactIdentity.contact_id == contact.id,
            ChannelAccount.is_active.is_(True),
        )
        .order_by(ChannelContactIdentity.updated_at.desc())
        .limit(1)
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="WhatsApp 頭像不可用")

    identity, account = row
    metadata = dict(identity.provider_metadata or {})
    cached_url = _cached_avatar_url(metadata)
    try:
        checked_at = float(metadata.get(_AVATAR_CHECKED_AT_KEY) or 0)
    except (TypeError, ValueError):
        checked_at = 0
    if checked_at and time.time() - checked_at < _AVATAR_CACHE_SECONDS:
        if cached_url:
            return _avatar_redirect(cached_url)
        raise HTTPException(status_code=404, detail="WhatsApp 頭像不可用")

    try:
        avatar_url = provider_for_account(account).profile_picture_url(
            identity.address or identity.external_user_id
        )
    except ChannelProviderError:
        if cached_url:
            return _avatar_redirect(cached_url)
        raise HTTPException(status_code=404, detail="WhatsApp 頭像不可用") from None

    metadata[_AVATAR_URL_KEY] = avatar_url
    metadata[_AVATAR_CHECKED_AT_KEY] = time.time()
    identity.provider_metadata = metadata
    db.commit()
    if not avatar_url:
        raise HTTPException(status_code=404, detail="WhatsApp 頭像不可用")
    return _avatar_redirect(avatar_url)


@router.patch("/{contact_id}", response_model=ContactSummary)
def update_contact(
    contact_id: int,
    payload: ContactUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    contact = db.get(Contact, contact_id)
    if contact is None or contact.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="联系人不存在")
    changes = payload.model_dump(exclude_unset=True)
    profile = {
        key: changes[key]
        for key in ("display_name", "language")
        if key in changes
    }
    if profile:
        _run_contact_action(
            db,
            user,
            "contact.update_profile",
            {"contact_id": contact.id, **profile},
        )
    if "tags" in changes:
        current_tags = {value.casefold(): value for value in contact.tags or []}
        requested_tags = {
            str(value).strip().casefold(): str(value).strip()
            for value in changes["tags"] or []
            if str(value).strip()
        }
        additions = [value for key, value in requested_tags.items() if key not in current_tags]
        removals = [value for key, value in current_tags.items() if key not in requested_tags]
        if additions:
            _run_contact_action(
                db,
                user,
                "contact.tags.add",
                {"contact_id": contact.id, "tags": additions},
            )
        if removals:
            _run_contact_action(
                db,
                user,
                "contact.tags.remove",
                {"contact_id": contact.id, "tags": removals},
            )
    if "custom_attributes" in changes:
        current_fields = public_contact_attributes(contact.custom_attributes)
        requested_fields = dict(changes["custom_attributes"] or {})
        fields_to_set = {
            key: value
            for key, value in requested_fields.items()
            if current_fields.get(key) != value
        }
        keys_to_remove = [key for key in current_fields if key not in requested_fields]
        if fields_to_set:
            _run_contact_action(
                db,
                user,
                "contact.custom_fields.set",
                {"contact_id": contact.id, "fields": fields_to_set},
            )
        if keys_to_remove:
            _run_contact_action(
                db,
                user,
                "contact.custom_fields.remove",
                {"contact_id": contact.id, "keys": keys_to_remove},
            )
    db.refresh(contact)
    return contact


@router.delete("/{contact_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_contact(
    contact_id: int,
    user: User = Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER)),
    db: Session = Depends(get_db),
):
    contact = db.get(Contact, contact_id)
    if contact is None or contact.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="联系人不存在")

    conversation_count = int(
        db.scalar(
            select(func.count(Conversation.id)).where(
                Conversation.tenant_id == user.tenant_id,
                Conversation.contact_id == contact.id,
            )
        )
        or 0
    )
    db.delete(contact)
    db.add(
        AuditLog(
            tenant_id=user.tenant_id,
            user_id=user.id,
            action="contact.deleted",
            entity_type="contact",
            entity_id=str(contact_id),
            details={"deleted_conversation_count": conversation_count},
        )
    )
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="联系人仍有关联资料，暂时无法删除",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
