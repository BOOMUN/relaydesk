from __future__ import annotations

import pytest

from backend.app.config import settings
from backend.app.services import model_gateway as gateway


@pytest.fixture(autouse=True)
def isolated_gateway(monkeypatch, tmp_path):
    gateway.reset_model_health()
    monkeypatch.setattr(gateway, "HEALTH_DIR", tmp_path)
    monkeypatch.setattr(settings, "ai_max_model_calls_per_turn", 2)
    yield
    gateway.reset_model_health()


class FakeModel:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    def invoke(self, value):
        self.calls += 1
        if self.error:
            raise self.error
        return value


def test_capacity_failure_never_calls_same_model_again_in_turn():
    model = FakeModel(RuntimeError("Selected model is at capacity"))
    with gateway.model_turn() as turn:
        with pytest.raises(RuntimeError):
            gateway.invoke_model(model, "first", stage="routing")
        with pytest.raises(gateway.ModelCallBlocked):
            gateway.invoke_model(model, "again", stage="generation")
        snapshot = turn.snapshot()
    assert model.calls == 1
    assert snapshot["fallback_used"]
    assert snapshot["failure_stage"] == "routing"
    assert snapshot["calls"][0]["error_code"] == "busy"


def test_successful_calls_are_bounded_and_stages_recorded():
    model = FakeModel()
    with gateway.model_turn() as turn:
        assert gateway.invoke_model(model, "one", stage="routing") == "one"
        assert gateway.invoke_model(model, "two", stage="generation") == "two"
        with pytest.raises(gateway.ModelCallBlocked, match="call_budget"):
            gateway.invoke_model(model, "three", stage="rewrite")
        assert turn.snapshot()["call_count"] == 2
    assert model.calls == 2


def test_auth_error_is_redacted_in_health_and_logs(monkeypatch, caplog):
    class AuthError(RuntimeError):
        status_code = 401
    monkeypatch.setattr(settings, "openai_model", "test-model")
    monkeypatch.setattr(settings, "openai_api_key", "test-key")
    with pytest.raises(AuthError):
        gateway.invoke_model(FakeModel(AuthError("private-customer-text SECRET-123")), "x", stage="routing")
    health = gateway.model_health()
    assert health["status"] == "auth_error"
    assert "SECRET-123" not in caplog.text
    assert "private-customer-text" not in str(health)


def test_deadline_prevents_starting_a_call_that_cannot_fit():
    model = FakeModel()
    with gateway.model_turn() as turn:
        turn.started -= settings.ai_turn_timeout_seconds
        with pytest.raises(gateway.ModelCallBlocked, match="deadline"):
            gateway.invoke_model(model, "x", stage="generation")
    assert model.calls == 0


def test_success_recovery_updates_real_health(monkeypatch):
    monkeypatch.setattr(settings, "openai_model", "test-model")
    monkeypatch.setattr(settings, "openai_api_key", "test-key")
    gateway.invoke_model(FakeModel(), "ok", stage="generation")
    result = gateway.model_health()
    assert result["status"] == "healthy"
    assert result["last_success_at"]
    assert result["in_flight"] == 0
