from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import ipaddress
import json
import logging
import secrets
from functools import lru_cache

from altcha import Payload, create_challenge, verify_solution
from fastapi import Request
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy.orm import Session

from ..config import settings
from ..models import AuthSecurityEvent, User


logger = logging.getLogger(__name__)

_KEY_PREFIX = "relaydesk:auth:v1"
_LOCAL_HMAC_SECRET = secrets.token_urlsafe(48)


class AuthSecurityUnavailable(RuntimeError):
    """Raised when a required authentication protection dependency is unavailable."""


class InvalidCaptcha(RuntimeError):
    """Raised when an ALTCHA proof is missing, invalid, expired, or replayed."""


@dataclass(frozen=True)
class LoginAttemptContext:
    identifier_hash: str
    ip_address: str
    ip_hash: str
    pair_hash: str
    user_agent: str


@dataclass(frozen=True)
class LoginProtectionState:
    captcha_required: bool = False
    locked: bool = False
    retry_after_seconds: int = 0
    account_failures: int = 0
    ip_failures: int = 0
    pair_failures: int = 0
    unlocked: bool = False


@dataclass(frozen=True)
class LoginFailureResult(LoginProtectionState):
    newly_locked: bool = False
    suspicious_ip: bool = False


def _hmac_secret() -> str:
    configured = settings.auth_altcha_hmac_secret
    if configured:
        return configured
    if settings.environment == "production":
        raise AuthSecurityUnavailable(
            "AGENTDESK_AUTH_ALTCHA_HMAC_SECRET must be configured in production"
        )
    return _LOCAL_HMAC_SECRET


def _digest(kind: str, value: str) -> str:
    return hmac.new(
        _hmac_secret().encode("utf-8"),
        f"{kind}\0{value}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _normalize_ip(raw: str | None) -> str:
    candidate = (raw or "").strip()
    try:
        return ipaddress.ip_address(candidate).compressed
    except ValueError:
        # Request.client is populated by Uvicorn's trusted proxy handling. Do
        # not fall back to an untrusted X-Forwarded-For header here.
        return "unknown"


def login_attempt_context(request: Request, email: str) -> LoginAttemptContext:
    identifier = email.strip().casefold()[:320]
    ip_address = _normalize_ip(request.client.host if request.client else None)
    identifier_hash = _digest("account", identifier)
    ip_hash = _digest("ip", ip_address)
    return LoginAttemptContext(
        identifier_hash=identifier_hash,
        ip_address=ip_address,
        ip_hash=ip_hash,
        pair_hash=_digest("pair", f"{identifier_hash}:{ip_hash}"),
        user_agent=request.headers.get("user-agent", "")[:512],
    )


@lru_cache(maxsize=1)
def get_auth_redis() -> Redis:
    return Redis.from_url(
        settings.auth_security_redis_url,
        decode_responses=True,
        socket_connect_timeout=1.5,
        socket_timeout=1.5,
        health_check_interval=30,
    )


def validate_auth_security_configuration() -> None:
    if not settings.auth_security_enabled:
        return
    if settings.auth_captcha_threshold >= settings.auth_lockout_threshold:
        raise RuntimeError(
            "AGENTDESK_AUTH_CAPTCHA_THRESHOLD must be below "
            "AGENTDESK_AUTH_LOCKOUT_THRESHOLD"
        )
    _hmac_secret()
    if settings.environment == "production":
        try:
            get_auth_redis().ping()
        except RedisError as exc:
            raise AuthSecurityUnavailable(
                "Redis is required for production login protection"
            ) from exc


def _redis_call(callback):
    try:
        return callback(get_auth_redis())
    except RedisError as exc:
        logger.exception("Login protection Redis operation failed")
        raise AuthSecurityUnavailable("Login protection is temporarily unavailable") from exc


def _key(kind: str, digest: str) -> str:
    return f"{_KEY_PREFIX}:{kind}:{digest}"


def _as_count(value: str | bytes | None) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def protection_state(context: LoginAttemptContext) -> LoginProtectionState:
    if not settings.auth_security_enabled:
        return LoginProtectionState()

    def inspect(client: Redis) -> LoginProtectionState:
        lock_keys = (
            _key("lock:account", context.identifier_hash),
            _key("lock:ip", context.ip_hash),
            _key("lock:pair", context.pair_hash),
        )
        lock_values = client.mget(lock_keys)
        locked = any(value is not None for value in lock_values)
        retry_after = 0
        if locked:
            retry_after = max(
                [max(0, int(client.ttl(key))) for key in lock_keys] or [0]
            )

        failure_keys = (
            _key("fail:account", context.identifier_hash),
            _key("fail:ip", context.ip_hash),
            _key("fail:pair", context.pair_hash),
        )
        failure_values = client.mget(failure_keys)
        counts = tuple(_as_count(value) for value in failure_values)

        unlocked = False
        marker_key = _key("lock-marker", context.pair_hash)
        if not locked and client.get(marker_key) is not None:
            # GETDEL makes the unlock audit event idempotent across workers.
            unlocked = client.getdel(marker_key) is not None

        return LoginProtectionState(
            captcha_required=max(counts) >= settings.auth_captcha_threshold,
            locked=locked,
            retry_after_seconds=retry_after,
            account_failures=counts[0],
            ip_failures=counts[1],
            pair_failures=counts[2],
            unlocked=unlocked,
        )

    return _redis_call(inspect)


def issue_captcha_ticket(context: LoginAttemptContext) -> str:
    ticket = secrets.token_urlsafe(32)
    ticket_value = json.dumps(
        {
            "identifier_hash": context.identifier_hash,
            "ip_hash": context.ip_hash,
            "pair_hash": context.pair_hash,
        },
        separators=(",", ":"),
    )

    def store(client: Redis) -> None:
        client.set(
            _key("captcha-ticket", ticket),
            ticket_value,
            ex=settings.auth_captcha_ttl_seconds,
        )

    _redis_call(store)
    return ticket


def create_captcha_challenge(ticket: str, request: Request) -> dict:
    if not settings.auth_security_enabled:
        raise InvalidCaptcha("CAPTCHA is not enabled")

    request_ip = _normalize_ip(request.client.host if request.client else None)
    request_ip_hash = _digest("ip", request_ip)

    def load_ticket(client: Redis) -> dict:
        # A ticket is single-use. A fresh login error issues a replacement if
        # the widget needs another challenge.
        raw = client.getdel(_key("captcha-ticket", ticket))
        if not raw:
            raise InvalidCaptcha("CAPTCHA ticket is invalid or expired")
        try:
            value = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise InvalidCaptcha("CAPTCHA ticket is invalid") from exc
        if not hmac.compare_digest(str(value.get("ip_hash", "")), request_ip_hash):
            raise InvalidCaptcha("CAPTCHA ticket does not match this request")
        return value

    ticket_value = _redis_call(load_ticket)
    nonce = secrets.token_urlsafe(24)
    binding = str(ticket_value["pair_hash"])

    def store_nonce(client: Redis) -> None:
        client.set(
            _key("captcha-nonce", nonce),
            binding,
            ex=settings.auth_captcha_ttl_seconds,
            nx=True,
        )

    _redis_call(store_nonce)
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=settings.auth_captcha_ttl_seconds
    )
    challenge = create_challenge(
        algorithm="PBKDF2/SHA-256",
        cost=settings.auth_altcha_cost,
        expires_at=expires_at,
        data={"nonce": nonce, "binding": binding},
        hmac_secret=_hmac_secret(),
    )
    return challenge.to_dict()


def verify_captcha(payload: str | None, context: LoginAttemptContext) -> None:
    if not payload:
        raise InvalidCaptcha("CAPTCHA proof is required")
    try:
        verification = verify_solution(payload, _hmac_secret())
        decoded = Payload.from_base64(payload)
        data = decoded.challenge.parameters.data or {}
        nonce = str(data.get("nonce", ""))
        binding = str(data.get("binding", ""))
    except Exception as exc:
        raise InvalidCaptcha("CAPTCHA proof is invalid") from exc

    if not verification.verified or verification.expired:
        raise InvalidCaptcha("CAPTCHA proof is invalid or expired")
    if not nonce or not hmac.compare_digest(binding, context.pair_hash):
        raise InvalidCaptcha("CAPTCHA proof does not match this login")

    def consume_nonce(client: Redis) -> None:
        stored = client.getdel(_key("captcha-nonce", nonce))
        if stored is None or not hmac.compare_digest(str(stored), context.pair_hash):
            raise InvalidCaptcha("CAPTCHA proof has expired or was already used")

    _redis_call(consume_nonce)


def record_login_failure(context: LoginAttemptContext) -> LoginFailureResult:
    if not settings.auth_security_enabled:
        return LoginFailureResult()

    def increment(client: Redis) -> LoginFailureResult:
        failure_keys = (
            _key("fail:account", context.identifier_hash),
            _key("fail:ip", context.ip_hash),
            _key("fail:pair", context.pair_hash),
        )
        with client.pipeline(transaction=True) as pipe:
            for key in failure_keys:
                pipe.incr(key)
                # A sliding window prevents a slow attack from avoiding the
                # threshold by placing attempts around a fixed boundary.
                pipe.expire(key, settings.auth_failure_window_seconds)
            results = pipe.execute()
        counts = (int(results[0]), int(results[2]), int(results[4]))
        effective_count = max(counts)

        suspicious_ip = False
        if effective_count >= settings.auth_captcha_threshold:
            suspicious_ip = bool(
                client.set(
                    _key("suspicious-ip", context.ip_hash),
                    "1",
                    ex=settings.auth_failure_window_seconds,
                    nx=True,
                )
            )

        newly_locked = False
        if effective_count >= settings.auth_lockout_threshold:
            lock_keys = (
                _key("lock:account", context.identifier_hash),
                _key("lock:ip", context.ip_hash),
                _key("lock:pair", context.pair_hash),
            )
            for key in lock_keys:
                newly_locked = bool(
                    client.set(
                        key,
                        "1",
                        ex=settings.auth_lockout_seconds,
                        nx=True,
                    )
                ) or newly_locked
            if newly_locked:
                client.set(
                    _key("lock-marker", context.pair_hash),
                    datetime.now(timezone.utc).isoformat(),
                    ex=max(86400, settings.auth_lockout_seconds * 2),
                )

        return LoginFailureResult(
            captcha_required=effective_count >= settings.auth_captcha_threshold,
            locked=effective_count >= settings.auth_lockout_threshold,
            retry_after_seconds=(settings.auth_lockout_seconds if newly_locked else 0),
            account_failures=counts[0],
            ip_failures=counts[1],
            pair_failures=counts[2],
            newly_locked=newly_locked,
            suspicious_ip=suspicious_ip,
        )

    return _redis_call(increment)


def clear_login_failures(context: LoginAttemptContext) -> None:
    if not settings.auth_security_enabled:
        return

    def clear(client: Redis) -> None:
        client.delete(
            _key("fail:account", context.identifier_hash),
            _key("fail:ip", context.ip_hash),
            _key("fail:pair", context.pair_hash),
            _key("suspicious-ip", context.ip_hash),
        )

    _redis_call(clear)


def write_auth_security_event(
    db: Session,
    event_type: str,
    context: LoginAttemptContext,
    *,
    user: User | None,
    details: dict | None = None,
) -> None:
    event = AuthSecurityEvent(
        tenant_id=user.tenant_id if user else None,
        user_id=user.id if user else None,
        event_type=event_type,
        identifier_hash=context.identifier_hash,
        ip_address=context.ip_address,
        user_agent=context.user_agent,
        details=details or {},
    )
    db.add(event)
    db.commit()
    logger.warning(
        "Authentication security event event=%s ip=%s user_id=%s",
        event_type,
        context.ip_address,
        user.id if user else None,
    )
