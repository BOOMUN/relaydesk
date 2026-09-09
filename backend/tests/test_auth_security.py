from __future__ import annotations

import time

from altcha import Challenge, Payload, solve_challenge
import pytest
from sqlalchemy import select

from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.models import AuthSecurityEvent
from backend.app.services import auth_security


class MemoryPipeline:
    def __init__(self, redis: "MemoryRedis"):
        self.redis = redis
        self.operations: list[tuple[str, tuple, dict]] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def incr(self, *args, **kwargs):
        self.operations.append(("incr", args, kwargs))
        return self

    def expire(self, *args, **kwargs):
        self.operations.append(("expire", args, kwargs))
        return self

    def execute(self):
        return [getattr(self.redis, name)(*args, **kwargs) for name, args, kwargs in self.operations]


class MemoryRedis:
    def __init__(self):
        self.now = time.monotonic()
        self.values: dict[str, str] = {}
        self.expires: dict[str, float] = {}

    def _purge(self, key: str) -> None:
        expires_at = self.expires.get(key)
        if expires_at is not None and expires_at <= self.now:
            self.values.pop(key, None)
            self.expires.pop(key, None)

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def ping(self):
        return True

    def get(self, key: str):
        self._purge(key)
        return self.values.get(key)

    def mget(self, keys):
        return [self.get(key) for key in keys]

    def getdel(self, key: str):
        value = self.get(key)
        self.values.pop(key, None)
        self.expires.pop(key, None)
        return value

    def set(self, key: str, value, *, ex=None, nx=False):
        self._purge(key)
        if nx and key in self.values:
            return False
        self.values[key] = str(value)
        if ex is not None:
            self.expires[key] = self.now + int(ex)
        else:
            self.expires.pop(key, None)
        return True

    def incr(self, key: str):
        value = int(self.get(key) or 0) + 1
        self.values[key] = str(value)
        return value

    def expire(self, key: str, seconds: int):
        if self.get(key) is None:
            return False
        self.expires[key] = self.now + int(seconds)
        return True

    def ttl(self, key: str):
        if self.get(key) is None:
            return -2
        if key not in self.expires:
            return -1
        return max(0, int(self.expires[key] - self.now))

    def delete(self, *keys: str):
        removed = 0
        for key in keys:
            self._purge(key)
            if key in self.values:
                removed += 1
                self.values.pop(key, None)
                self.expires.pop(key, None)
        return removed

    def pipeline(self, *, transaction=True):
        del transaction
        return MemoryPipeline(self)


@pytest.fixture
def protected_login(monkeypatch):
    redis = MemoryRedis()
    monkeypatch.setattr(settings, "auth_security_enabled", True)
    monkeypatch.setattr(settings, "auth_captcha_threshold", 5)
    monkeypatch.setattr(settings, "auth_lockout_threshold", 10)
    monkeypatch.setattr(settings, "auth_failure_window_seconds", 900)
    monkeypatch.setattr(settings, "auth_lockout_seconds", 900)
    monkeypatch.setattr(settings, "auth_captcha_ttl_seconds", 300)
    monkeypatch.setattr(settings, "auth_altcha_cost", 100)
    monkeypatch.setattr(settings, "auth_altcha_hmac_secret", "test-secret-with-at-least-32-characters")
    monkeypatch.setattr(auth_security, "get_auth_redis", lambda: redis)
    return redis


def _wrong_login(client, *, captcha_payload: str | None = None):
    body = {"email": "admin@test.local", "password": "incorrect-password"}
    if captcha_payload:
        body["captcha_payload"] = captcha_payload
    return client.post("/api/auth/login", json=body)


def _solve_challenge(client, challenge_url: str) -> str:
    response = client.get(challenge_url)
    assert response.status_code == 200
    challenge = Challenge.from_dict(response.json())
    solution = solve_challenge(challenge)
    assert solution is not None
    return Payload(challenge, solution).to_base64()


def test_progressive_captcha_lock_replay_and_unlock(client, protected_login):
    for _ in range(4):
        response = _wrong_login(client)
        assert response.status_code == 401
        assert response.json()["detail"] == {
            "code": "invalid_credentials",
            "message": "账号或密码错误",
            "captcha_required": False,
        }

    fifth = _wrong_login(client)
    assert fifth.status_code == 401
    assert fifth.json()["detail"]["message"] == "账号或密码错误"
    assert fifth.json()["detail"]["captcha_required"] is True
    challenge_url = fifth.json()["detail"]["captcha_challenge_url"]

    proof = _solve_challenge(client, challenge_url)
    assert client.get(challenge_url).status_code == 404
    sixth = _wrong_login(client, captcha_payload=proof)
    assert sixth.status_code == 401
    assert sixth.json()["detail"]["captcha_required"] is True

    replay = _wrong_login(client, captcha_payload=proof)
    assert replay.status_code == 401
    assert replay.json()["detail"]["message"] == "账号或密码错误"
    with SessionLocal() as db:
        recorded_failures = list(
            db.scalars(
                select(AuthSecurityEvent).where(
                    AuthSecurityEvent.event_type == "auth.login.failure"
                )
            )
        )
    assert len(recorded_failures) == 6

    response = sixth
    for expected_count in range(7, 11):
        proof = _solve_challenge(
            client, response.json()["detail"]["captcha_challenge_url"]
        )
        response = _wrong_login(client, captcha_payload=proof)
        expected_status = 429 if expected_count == 10 else 401
        assert response.status_code == expected_status
        assert response.json()["detail"]["message"] == "账号或密码错误"

    assert response.headers["retry-after"] == "900"
    assert response.json()["detail"]["retry_after_seconds"] == 900
    assert len([key for key in protected_login.values if ":lock:account:" in key]) == 1
    assert len([key for key in protected_login.values if ":lock:ip:" in key]) == 1
    locked_correct = client.post(
        "/api/auth/login",
        json={"email": "admin@test.local", "password": "TestPassword123!"},
    )
    assert locked_correct.status_code == 429
    assert locked_correct.json()["detail"]["message"] == "账号或密码错误"

    protected_login.advance(901)
    unlocked = client.post(
        "/api/auth/login",
        json={"email": "admin@test.local", "password": "TestPassword123!"},
    )
    assert unlocked.status_code == 200

    with SessionLocal() as db:
        events = list(
            db.scalars(
                select(AuthSecurityEvent).order_by(AuthSecurityEvent.id.asc())
            )
        )
    event_types = [event.event_type for event in events]
    assert event_types.count("auth.login.failure") == 10
    assert event_types.count("auth.login.suspicious_ip") == 1
    assert event_types.count("auth.login.locked") == 1
    assert event_types.count("auth.login.unlocked") == 1
    assert event_types.count("auth.captcha.failure") == 1
    assert all("password" not in event.details for event in events)


def test_success_clears_early_failure_counters(client, protected_login):
    for _ in range(4):
        assert _wrong_login(client).status_code == 401

    success = client.post(
        "/api/auth/login",
        json={"email": "admin@test.local", "password": "TestPassword123!"},
    )
    assert success.status_code == 200
    client.post("/api/auth/logout")

    next_failure = _wrong_login(client)
    assert next_failure.status_code == 401
    assert next_failure.json()["detail"]["captcha_required"] is False
