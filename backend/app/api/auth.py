from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..dependencies import get_current_user
from ..models import User
from ..schemas import BootstrapResponse, IntegrationStatus, LoginRequest, UserResponse
from ..security import (
    COOKIE_NAME,
    create_session,
    delete_session,
    hash_password,
    verify_password,
)
from ..services.auth_security import (
    AuthSecurityUnavailable,
    InvalidCaptcha,
    LoginAttemptContext,
    clear_login_failures,
    create_captcha_challenge,
    issue_captcha_ticket,
    login_attempt_context,
    protection_state,
    record_login_failure,
    verify_captcha,
    write_auth_security_event,
)


router = APIRouter(prefix="/api/auth", tags=["auth"])
_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


def serialize_user(user: User) -> UserResponse:
    return UserResponse.model_validate(user)


def _raise_login_error(
    *,
    captcha_required: bool = False,
    context: LoginAttemptContext | None = None,
    retry_after_seconds: int = 0,
) -> None:
    detail: dict[str, object] = {
        "code": "invalid_credentials",
        "message": "账号或密码错误",
        "captcha_required": captcha_required,
    }
    if captcha_required and context is not None and retry_after_seconds <= 0:
        ticket = issue_captcha_ticket(context)
        detail["captcha_challenge_url"] = (
            f"/api/auth/captcha/challenge?ticket={ticket}"
        )
    headers = {"Cache-Control": "no-store"}
    if retry_after_seconds > 0:
        detail["retry_after_seconds"] = retry_after_seconds
        headers["Retry-After"] = str(retry_after_seconds)
    raise HTTPException(
        status_code=(
            status.HTTP_429_TOO_MANY_REQUESTS
            if retry_after_seconds > 0
            else status.HTTP_401_UNAUTHORIZED
        ),
        detail=detail,
        headers=headers,
    )


@router.get("/captcha/challenge")
def captcha_challenge(
    request: Request,
    response: Response,
    ticket: str = Query(min_length=20, max_length=160),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_captcha_challenge(ticket, request)
    except InvalidCaptcha as exc:
        raise HTTPException(status_code=404, detail="验证请求无效，请重新登录") from exc
    except AuthSecurityUnavailable as exc:
        raise HTTPException(status_code=503, detail="登录暂时不可用，请稍后重试") from exc


@router.post("/login", response_model=BootstrapResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    normalized_email = payload.email.strip().casefold()
    user = db.scalar(select(User).where(User.email == normalized_email))
    context = login_attempt_context(request, normalized_email)
    try:
        state = protection_state(context)
        if state.unlocked:
            write_auth_security_event(
                db,
                "auth.login.unlocked",
                context,
                user=user,
                details={"lockout_seconds": settings.auth_lockout_seconds},
            )
        if state.locked:
            _raise_login_error(
                captcha_required=True,
                context=context,
                retry_after_seconds=max(1, state.retry_after_seconds),
            )
        if state.captcha_required:
            try:
                verify_captcha(payload.captcha_payload, context)
            except InvalidCaptcha:
                write_auth_security_event(
                    db,
                    "auth.captcha.failure",
                    context,
                    user=user,
                    details={"reason": "missing_invalid_expired_or_replayed"},
                )
                _raise_login_error(captcha_required=True, context=context)
    except AuthSecurityUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="登录暂时不可用，请稍后重试",
            headers={"Cache-Control": "no-store"},
        ) from exc

    encoded_password = user.password_hash if user else _DUMMY_PASSWORD_HASH
    password_matches = verify_password(payload.password, encoded_password)
    if user is None or not user.is_active or not password_matches:
        try:
            failure = record_login_failure(context)
            count_details = {
                "account_failures": failure.account_failures,
                "ip_failures": failure.ip_failures,
                "pair_failures": failure.pair_failures,
                "window_seconds": settings.auth_failure_window_seconds,
            }
            write_auth_security_event(
                db,
                "auth.login.failure",
                context,
                user=user,
                details=count_details,
            )
            if failure.suspicious_ip:
                write_auth_security_event(
                    db,
                    "auth.login.suspicious_ip",
                    context,
                    user=user,
                    details=count_details,
                )
            if failure.newly_locked:
                write_auth_security_event(
                    db,
                    "auth.login.locked",
                    context,
                    user=user,
                    details={
                        **count_details,
                        "lockout_seconds": settings.auth_lockout_seconds,
                    },
                )
            _raise_login_error(
                captcha_required=failure.captcha_required,
                context=context,
                retry_after_seconds=(
                    settings.auth_lockout_seconds if failure.locked else 0
                ),
            )
        except AuthSecurityUnavailable as exc:
            raise HTTPException(
                status_code=503,
                detail="登录暂时不可用，请稍后重试",
                headers={"Cache-Control": "no-store"},
            ) from exc

    try:
        clear_login_failures(context)
    except AuthSecurityUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="登录暂时不可用，请稍后重试",
            headers={"Cache-Control": "no-store"},
        ) from exc
    token, expires_at = create_session(db, user)
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="lax",
        secure=settings.environment == "production",
        expires=expires_at,
        path="/",
    )
    return bootstrap_payload(user)


@router.get("/me", response_model=BootstrapResponse)
def me(user: User = Depends(get_current_user)):
    return bootstrap_payload(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    delete_session(db, request.cookies.get(COOKIE_NAME))
    response.delete_cookie(COOKIE_NAME, path="/")


def bootstrap_payload(user: User) -> BootstrapResponse:
    return BootstrapResponse(
        app_name=settings.app_name,
        user=serialize_user(user),
        integration=IntegrationStatus(
            openai=settings.openai_enabled,
            whatsapp=settings.whatsapp_enabled,
            whatsapp_provider=settings.whatsapp_provider,
            mode="live" if settings.whatsapp_enabled else "demo",
        ),
    )
