from __future__ import annotations

import httpx
from sqlalchemy import select

from backend.app.channels.evolution import EvolutionChannelProvider
from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.models import ChannelAccount, ChannelContactIdentity
from backend.app.services.whatsapp import EvolutionClient


def test_evolution_connect_creates_instance_and_configures_webhook(monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_provider", "evolution")
    monkeypatch.setattr(settings, "evolution_api_url", "http://evolution.test")
    monkeypatch.setattr(settings, "evolution_api_key", "test-api-key")
    monkeypatch.setattr(settings, "evolution_instance_name", "agentdesk")
    monkeypatch.setattr(
        settings,
        "evolution_webhook_url",
        "http://host.docker.internal:8000/api/webhooks/evolution",
    )
    monkeypatch.setattr(settings, "evolution_webhook_secret", "test-webhook-secret")
    calls: list[tuple[str, str, dict | None]] = []

    def fake_request(method, url, *, headers, json, timeout):
        calls.append((method, url, json))
        request = httpx.Request(method, url)
        if url.endswith("/instance/connectionState/agentdesk"):
            return httpx.Response(404, json={"message": "not found"}, request=request)
        if url.endswith("/instance/create"):
            return httpx.Response(201, json={"instance": {"status": "connecting"}}, request=request)
        if url.endswith("/webhook/set/agentdesk"):
            return httpx.Response(201, json={"enabled": True}, request=request)
        if url.endswith("/instance/connect/agentdesk"):
            return httpx.Response(200, json={"base64": "cXItY29kZQ=="}, request=request)
        raise AssertionError(f"Unexpected request: {method} {url}")

    monkeypatch.setattr(httpx, "request", fake_request)

    result = EvolutionClient().connect()

    assert result.state == "connecting"
    assert result.qr_code == "data:image/png;base64,cXItY29kZQ=="
    assert [call[1] for call in calls] == [
        "http://evolution.test/instance/connectionState/agentdesk",
        "http://evolution.test/instance/create",
        "http://evolution.test/webhook/set/agentdesk",
        "http://evolution.test/instance/connect/agentdesk",
    ]
    webhook_payload = calls[2][2]
    assert webhook_payload is not None
    assert webhook_payload["webhook"]["headers"] == {
        "X-AgentDesk-Webhook-Secret": "test-webhook-secret"
    }


def test_contact_avatar_uses_evolution_profile_picture_and_cache(
    authenticated_client,
    monkeypatch,
):
    created = authenticated_client.post(
        "/api/demo/inbound",
        json={
            "phone": "+8613900099911",
            "display_name": "Avatar customer",
            "body": "Hello",
        },
    )
    assert created.status_code == 201
    contact_id = created.json()["conversation"]["contact"]["id"]

    with SessionLocal() as db:
        identity = db.scalar(
            select(ChannelContactIdentity).where(
                ChannelContactIdentity.contact_id == contact_id
            )
        )
        assert identity is not None
        account = db.get(ChannelAccount, identity.channel_account_id)
        assert account is not None
        account.provider = "evolution"
        account.instance_name = "agentdesk"
        db.commit()

    calls: list[str] = []

    def profile_picture(_provider, address: str) -> str:
        calls.append(address)
        return "https://pps.whatsapp.net/avatar-test.jpg"

    monkeypatch.setattr(
        EvolutionChannelProvider,
        "profile_picture_url",
        profile_picture,
    )
    first = authenticated_client.get(
        f"/api/contacts/{contact_id}/avatar",
        follow_redirects=False,
    )
    assert first.status_code == 307
    assert first.headers["location"] == "https://pps.whatsapp.net/avatar-test.jpg"
    assert first.headers["cache-control"] == "private, max-age=300"
    assert len(calls) == 1

    cached = authenticated_client.get(
        f"/api/contacts/{contact_id}/avatar",
        follow_redirects=False,
    )
    assert cached.status_code == 307
    assert cached.headers["location"] == "https://pps.whatsapp.net/avatar-test.jpg"
    assert len(calls) == 1
