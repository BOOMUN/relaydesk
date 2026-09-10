"""Authenticated, tenant-scoped preview conversations with the AI engine.

This route never enters inbound processing or executes action proposals. It
therefore cannot create customer messages, send WhatsApp messages or hand off
a real conversation. Browser history is treated as untrusted dialogue input.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from ..database import get_db
from ..dependencies import require_roles
from ..models import User, UserRole
from ..services import ai_engine
from ..services.model_gateway import model_health


router = APIRouter(prefix="/api/agent-preview", tags=["ai-agent"])


class PreviewHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AgentPreviewRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[PreviewHistoryItem] = Field(default_factory=list, max_length=24)
    session_id: str | None = Field(default=None, max_length=80)

    @field_validator("message")
    @classmethod
    def nonempty_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("请输入对话内容")
        return value


@router.post("")
def preview_agent(
    payload: AgentPreviewRequest,
    user: User = Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER)),
    db: Session = Depends(get_db),
):
    try:
        result = ai_engine.run(
            db,
            tenant_id=user.tenant_id,
            conversation_id=-user.id,
            customer_name="预览访客",
            customer_phone="",
            message=payload.message,
            history=[item.model_dump() for item in payload.history],
            session_id=payload.session_id or None,
            # Preview chats are throwaway tests: never read or write the
            # cross-session customer memory that real WhatsApp chats use.
            use_memory=False,
        )
    except Exception as exc:
        # Provider exception bodies can contain credentials or prompt text.
        raise HTTPException(status_code=502, detail="本次对话未能完成,请重试") from exc
    finally:
        # The preview must stay non-persistent.
        db.rollback()
    diagnostics = dict(result.model_diagnostics or {})
    reply_mode = "fallback" if result.route == "fallback" else (
        "model" if any(call.get("status") == "success" for call in diagnostics.get("calls", [])) else "guided"
    )
    return {
        "answer": result.answer,
        "reply_parts": result.reply_parts or [result.answer],
        "sources": result.sources,
        "language": result.language,
        "route": result.route,
        "reason": result.reason,
        "handoff": result.handoff,
        "awaiting_input": result.awaiting_input,
        "dialogue_state": result.dialogue_state,
        "model_diagnostics": diagnostics,
        "trace": dict(result.trace or {}),
        "profile_version_id": result.agent_profile_version_id,
        "reply_mode": reply_mode,
        "health": model_health(),
    }
