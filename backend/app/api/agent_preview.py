"""Authenticated, tenant-scoped conversations with the published AI workflow.

This route never enters inbound processing or executes action proposals. It
therefore cannot create customer messages, send WhatsApp messages or hand off
a real conversation. Browser history is treated as untrusted dialogue input.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from ..database import get_db
from ..dependencies import require_roles
from ..models import User, UserRole
from ..services.agent import support_agent_workflow
from ..services.agent_profiles import published_agent_configuration
from ..services.model_gateway import model_health


router = APIRouter(prefix="/api/agent-preview", tags=["ai-agent"])


class PreviewHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AgentPreviewRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[PreviewHistoryItem] = Field(default_factory=list, max_length=24)
    dialogue_state: dict[str, Any] | None = None

    @field_validator("message")
    @classmethod
    def nonempty_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("请输入试聊内容")
        return value

    @field_validator("dialogue_state")
    @classmethod
    def bounded_state(cls, value):
        if value is not None and len(json.dumps(value, ensure_ascii=False)) > 32000:
            raise ValueError("试聊上下文过长，请重新开始")
        return value


@router.post("")
def preview_agent(
    payload: AgentPreviewRequest,
    user: User = Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER)),
    db: Session = Depends(get_db),
):
    profile = published_agent_configuration(db, user.tenant_id)
    if profile is None:
        raise HTTPException(status_code=409, detail="请先发布 AI 代理配置，再开始试聊")
    try:
        result = support_agent_workflow.run(
            db,
            tenant_id=user.tenant_id,
            conversation_id=-user.id,
            customer_name="试聊访客",
            customer_phone="",
            message=payload.message,
            history=[item.model_dump() for item in payload.history],
            previous_dialogue_state=payload.dialogue_state,
        )
    except Exception as exc:
        # Provider exception bodies can contain credentials or prompt text.
        raise HTTPException(status_code=502, detail="本次试聊未能完成，请重试；已有对话仍保留") from exc
    finally:
        # Workflow tools return proposals, never execute them. Also discard any
        # incidental session changes so the preview remains non-persistent.
        db.rollback()
    diagnostics = dict(result.model_diagnostics or {})
    reply_mode = "fallback" if diagnostics.get("fallback_used") else (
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
        "profile_version_id": result.agent_profile_version_id or profile.get("version_id"),
        "reply_mode": reply_mode,
        "health": model_health(),
    }
