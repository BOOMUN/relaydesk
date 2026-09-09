from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.models import KnowledgeDocument, KnowledgeLearningTopic, Tenant
from backend.app.services.knowledge_learning import retrieve_learned_documents


def _create_review_candidate(
    client: TestClient,
    *,
    phone: str,
    question: str = "AGENTDESK-LEARNING-REVIEW-TEST",
) -> dict:
    inbound = client.post(
        "/api/demo/inbound",
        json={
            "phone": phone,
            "display_name": "Learning review customer",
            "body": question,
        },
    )
    assert inbound.status_code == 201
    conversation_id = inbound.json()["conversation"]["id"]
    reply = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"body": "This diagnostic marker is safe to ignore.", "internal": False},
    )
    assert reply.status_code == 200
    topics = client.get("/api/knowledge/learning")
    assert topics.status_code == 200
    candidate = next(
        item for item in topics.json() if item["canonical_question"] == question
    )
    assert candidate["status"] == "pending_review"
    return candidate


def test_agent_cannot_review_learning_candidate(authenticated_client: TestClient):
    candidate = _create_review_candidate(
        authenticated_client,
        phone="+8613900010291",
    )
    created = authenticated_client.post(
        "/api/agents",
        json={
            "name": "Learning review agent",
            "email": "learning.review.agent@test.local",
            "password": "AgentPassword123!",
            "role": "agent",
        },
    )
    assert created.status_code == 201
    assert authenticated_client.post("/api/auth/logout").status_code == 204
    login = authenticated_client.post(
        "/api/auth/login",
        json={
            "email": "learning.review.agent@test.local",
            "password": "AgentPassword123!",
        },
    )
    assert login.status_code == 200

    review = authenticated_client.post(
        f"/api/knowledge/learning/{candidate['id']}/review",
        json={"decision": "approved"},
    )
    assert review.status_code == 403

    with SessionLocal() as db:
        topic = db.get(KnowledgeLearningTopic, candidate["id"])
        assert topic is not None
        assert topic.status == "pending_review"
        document = db.get(KnowledgeDocument, topic.knowledge_document_id)
        assert document is not None
        assert document.is_active is False


def test_learning_review_is_tenant_scoped(authenticated_client: TestClient):
    with SessionLocal() as db:
        other_tenant = Tenant(name="Other workspace", slug="other-learning-workspace")
        db.add(other_tenant)
        db.flush()
        other_topic = KnowledgeLearningTopic(
            tenant_id=other_tenant.id,
            topic_key="other-tenant-learning-topic",
            canonical_question="Other tenant private question",
            status="pending_review",
            answer="Other tenant private answer",
            summary="Private candidate",
            example_questions=["Other tenant private question"],
            occurrence_count=1,
            pending_count=0,
        )
        db.add(other_topic)
        db.commit()
        other_topic_id = other_topic.id

    review = authenticated_client.post(
        f"/api/knowledge/learning/{other_topic_id}/review",
        json={"decision": "approved"},
    )
    assert review.status_code == 404
    assert all(
        item["id"] != other_topic_id
        for item in authenticated_client.get("/api/knowledge/learning").json()
    )


def test_learning_review_rejects_pii_and_keeps_candidate_isolated(
    authenticated_client: TestClient,
):
    question = "AGENTDESK-LEARNING-PII-TEST"
    candidate = _create_review_candidate(
        authenticated_client,
        phone="+8613900010292",
        question=question,
    )

    review = authenticated_client.post(
        f"/api/knowledge/learning/{candidate['id']}/review",
        json={
            "decision": "approved",
            "answer": "Please email alice@example.com for the private account details.",
        },
    )
    assert review.status_code == 422

    with SessionLocal() as db:
        topic = db.scalar(
            select(KnowledgeLearningTopic).where(
                KnowledgeLearningTopic.id == candidate["id"]
            )
        )
        assert topic is not None
        assert topic.status == "pending_review"
        assert topic.reviewed_at is None
        document = db.get(KnowledgeDocument, topic.knowledge_document_id)
        assert document is not None
        assert document.is_active is False
        assert retrieve_learned_documents(db, topic.tenant_id, question) == []
