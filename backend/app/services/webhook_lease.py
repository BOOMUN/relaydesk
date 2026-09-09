"""Per-thread webhook lease fencing for externally visible side effects."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import ChannelWebhookEvent, utcnow


class WebhookLeaseLostError(RuntimeError):
    """The worker no longer owns the webhook event it is processing."""


@dataclass(frozen=True, slots=True)
class WebhookLease:
    event_id: int
    lock_token: str


_ACTIVE_WEBHOOK_LEASE: ContextVar[WebhookLease | None] = ContextVar(
    "agentdesk_active_webhook_lease", default=None
)


@contextmanager
def webhook_lease_scope(event_id: int, lock_token: str) -> Iterator[None]:
    token = _ACTIVE_WEBHOOK_LEASE.set(WebhookLease(event_id, lock_token))
    try:
        yield
    finally:
        _ACTIVE_WEBHOOK_LEASE.reset(token)


def assert_active_webhook_lease(db: Session) -> None:
    """Fence a side effect when the current worker has lost its event lease."""

    lease = _ACTIVE_WEBHOOK_LEASE.get()
    if lease is None:
        return
    owned = db.scalar(
        select(ChannelWebhookEvent.id).where(
            ChannelWebhookEvent.id == lease.event_id,
            ChannelWebhookEvent.status == "processing",
            ChannelWebhookEvent.lock_token == lease.lock_token,
            ChannelWebhookEvent.lease_until.is_not(None),
            ChannelWebhookEvent.lease_until > utcnow(),
        )
    )
    if owned is None:
        raise WebhookLeaseLostError("Webhook event lease was lost before side effect")


def has_webhook_lease_scope() -> bool:
    return _ACTIVE_WEBHOOK_LEASE.get() is not None


__all__ = [
    "WebhookLeaseLostError",
    "assert_active_webhook_lease",
    "has_webhook_lease_scope",
    "webhook_lease_scope",
]
