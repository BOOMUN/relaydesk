from __future__ import annotations

import hashlib
import math
import re
from difflib import SequenceMatcher

from langchain_core.documents import Document
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from ..config import settings

from ..models import (
    AuditLog,
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeLearningEvent,
    KnowledgeLearningTopic,
    Message,
    MessageSender,
    User,
    utcnow,
)
from .embeddings import embed_query
from .knowledge import normalize_retrieval_text
from .knowledge_ingestion import rebuild_document_chunks


LEARNING_CATEGORY = "agent_learning"
LEARNING_SOURCE_PREFIX = "agent-learning://topic/"
_PENDING_SIMILARITY_THRESHOLD = 0.78
_LEARNED_LEXICAL_THRESHOLD = 0.72
_LEARNED_SEMANTIC_THRESHOLD = 0.70
_CACHE_KEY = "agentdesk_learning_retrieval_cache"


def normalize_learning_question(value: str) -> str:
    normalized = normalize_retrieval_text(value)
    normalized = re.sub(
        r"^(?:请问|請問|想问一下|想問一下|麻烦问一下|麻煩問一下|可以告诉我|可以告訴我|"
        r"could you tell me|can you tell me|please)\s*",
        "",
        normalized,
        flags=re.I,
    )
    return re.sub(r"[^0-9a-z\u3400-\u9fff]+", "", normalized)


def _ngrams(value: str, width: int = 2) -> set[str]:
    if not value:
        return set()
    if len(value) <= width:
        return {value}
    return {value[index : index + width] for index in range(len(value) - width + 1)}


def question_similarity(left: str, right: str) -> float:
    left_normalized = normalize_learning_question(left)
    right_normalized = normalize_learning_question(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized == right_normalized:
        return 1.0
    sequence_score = SequenceMatcher(
        None,
        left_normalized,
        right_normalized,
        autojunk=False,
    ).ratio()
    left_ngrams = _ngrams(left_normalized)
    right_ngrams = _ngrams(right_normalized)
    union = left_ngrams | right_ngrams
    ngram_score = len(left_ngrams & right_ngrams) / len(union) if union else 0.0
    return max(sequence_score, ngram_score)


def _topic_key(question: str) -> str:
    return hashlib.sha256(normalize_learning_question(question).encode("utf-8")).hexdigest()


def _clear_retrieval_cache(db: Session) -> None:
    db.info.pop(_CACHE_KEY, None)


def _append_example(topic: KnowledgeLearningTopic, question: str) -> None:
    examples = list(topic.example_questions or [])
    normalized = normalize_learning_question(question)
    if normalized and all(normalize_learning_question(item) != normalized for item in examples):
        examples.append(question.strip()[:2000])
    topic.example_questions = examples[-20:]


def _find_capture_topic(
    db: Session,
    tenant_id: int,
    question: str,
) -> KnowledgeLearningTopic | None:
    exact = db.scalar(
        select(KnowledgeLearningTopic).where(
            KnowledgeLearningTopic.tenant_id == tenant_id,
            KnowledgeLearningTopic.topic_key == _topic_key(question),
        )
    )
    if exact is not None:
        return exact
    candidates = db.scalars(
        select(KnowledgeLearningTopic)
        .where(KnowledgeLearningTopic.tenant_id == tenant_id)
        .order_by(KnowledgeLearningTopic.last_seen_at.desc())
        .limit(250)
    ).all()
    scored = [
        (question_similarity(question, topic.canonical_question), topic)
        for topic in candidates
    ]
    if not scored:
        return None
    score, topic = max(scored, key=lambda item: item[0])
    return topic if score >= _PENDING_SIMILARITY_THRESHOLD else None


def capture_unresolved_question(
    db: Session,
    *,
    tenant_id: int,
    conversation_id: int,
    customer_message_id: int,
    ai_message_id: int | None,
    language: str,
    reason: str,
) -> KnowledgeLearningTopic | None:
    """Idempotently record one question that the AI could not answer reliably."""

    existing_event = db.scalar(
        select(KnowledgeLearningEvent).where(
            KnowledgeLearningEvent.tenant_id == tenant_id,
            KnowledgeLearningEvent.customer_message_id == customer_message_id,
        )
    )
    if existing_event is not None:
        return db.get(KnowledgeLearningTopic, existing_event.topic_id)
    customer_message = db.get(Message, customer_message_id)
    if (
        customer_message is None
        or customer_message.tenant_id != tenant_id
        or customer_message.conversation_id != conversation_id
        or customer_message.sender_type != MessageSender.CUSTOMER.value
        or customer_message.content_type != "text"
        or not customer_message.body.strip()
    ):
        return None

    question = customer_message.body.strip()[:4096]
    topic = _find_capture_topic(db, tenant_id, question)
    now = utcnow()
    if topic is None:
        topic = KnowledgeLearningTopic(
            tenant_id=tenant_id,
            topic_key=_topic_key(question),
            canonical_question=question,
            language=language or "unknown",
            status="pending",
            example_questions=[question],
            occurrence_count=1,
            pending_count=1,
            last_seen_at=now,
            created_at=now,
            updated_at=now,
        )
        db.add(topic)
        db.flush()
    else:
        topic.occurrence_count += 1
        topic.pending_count += 1
        topic.last_seen_at = now
        topic.updated_at = now
        _append_example(topic, question)

    event = KnowledgeLearningEvent(
        tenant_id=tenant_id,
        topic_id=topic.id,
        conversation_id=conversation_id,
        customer_message_id=customer_message_id,
        ai_message_id=ai_message_id,
        question=question,
        language=language or "unknown",
        reason=(reason or "insufficient_evidence")[:500],
        status="pending",
        created_at=now,
    )
    db.add(event)
    db.add(
        AuditLog(
            tenant_id=tenant_id,
            action="knowledge.learning_question_captured",
            entity_type="knowledge_learning_topic",
            entity_id=str(topic.id),
            details={
                "conversation_id": conversation_id,
                "customer_message_id": customer_message_id,
                "reason": event.reason,
            },
        )
    )
    _clear_retrieval_cache(db)
    db.commit()
    db.refresh(topic)
    return topic


def _summary_for(topic: KnowledgeLearningTopic, answered_count: int) -> str:
    answer = re.sub(r"\s+", " ", topic.answer).strip()
    if answered_count <= 1:
        prefix = "已根据 1 次人工客服回复确认"
    else:
        prefix = f"已根据 {answered_count} 次人工客服回复持续更新"
    return (
        f"{prefix}，累计覆盖 {topic.occurrence_count} 次相似提问。"
        f"当前标准回答：{answer[:1600]}"
    )


def _document_content(topic: KnowledgeLearningTopic) -> str:
    examples = list(topic.example_questions or [])
    example_lines = "\n".join(f"- {item}" for item in examples[:12])
    return (
        "# 客服确认学习\n\n"
        f"## 适用问题\n{topic.canonical_question}\n\n"
        f"## 客服确认的标准回答\n{topic.answer}\n\n"
        f"## 持续总结\n{topic.summary}\n\n"
        f"## 相似问法\n{example_lines or '- 暂无其他问法'}\n\n"
        "## 使用边界\n仅在问题语义相近时参考本回答。"
        "商品价格、库存、订单状态及敏感操作仍必须读取对应的结构化实时数据。"
    )


def learn_from_agent_reply(
    db: Session,
    *,
    conversation_id: int,
    user: User,
    agent_message: Message,
) -> KnowledgeLearningTopic | None:
    """Capture a staff reply as an unpublished review candidate."""

    if (
        settings.agent_learning_mode == "disabled"
        or
        agent_message.tenant_id != user.tenant_id
        or agent_message.conversation_id != conversation_id
        or agent_message.sender_type != MessageSender.AGENT.value
        or agent_message.direction == "internal"
        or not agent_message.body.strip()
    ):
        return None
    event = db.scalar(
        select(KnowledgeLearningEvent)
        .where(
            KnowledgeLearningEvent.tenant_id == user.tenant_id,
            KnowledgeLearningEvent.conversation_id == conversation_id,
            KnowledgeLearningEvent.status == "pending",
        )
        .order_by(
            KnowledgeLearningEvent.customer_message_id.desc(),
            KnowledgeLearningEvent.id.desc(),
        )
        .limit(1)
    )
    if event is None:
        return None
    topic = db.get(KnowledgeLearningTopic, event.topic_id)
    if topic is None:
        return None

    now = utcnow()
    answer = agent_message.body.strip()[:4096]
    event.answer = answer
    event.agent_message_id = agent_message.id
    event.answered_by_user_id = user.id
    event.status = "pending_review"
    event.answered_at = now
    topic.answer = answer
    topic.status = "pending_review"
    topic.reviewed_by_user_id = None
    topic.reviewed_at = None
    topic.rejection_reason = None
    topic.pending_count = max(0, topic.pending_count - 1)
    topic.last_answered_by_user_id = user.id
    topic.answered_at = now
    topic.summarized_at = now
    topic.updated_at = now
    # SessionLocal deliberately disables autoflush. Persist the event state
    # before counting so the current reply is included in the running summary.
    db.flush()
    answered_count = int(
        db.scalar(
            select(func.count(KnowledgeLearningEvent.id)).where(
                KnowledgeLearningEvent.topic_id == topic.id,
                KnowledgeLearningEvent.status.in_(["pending_review", "approved"]),
            )
        )
        or 0
    )
    topic.summary = _summary_for(topic, answered_count)

    document = (
        db.get(KnowledgeDocument, topic.knowledge_document_id)
        if topic.knowledge_document_id is not None
        else None
    )
    if document is None:
        document = KnowledgeDocument(
            tenant_id=user.tenant_id,
            title=f"客服确认：{topic.canonical_question[:80]}",
            content=_document_content(topic),
            source=f"{LEARNING_SOURCE_PREFIX}{topic.id}",
            category=LEARNING_CATEGORY,
            is_active=False,
            created_at=now,
            updated_at=now,
        )
        db.add(document)
        db.flush()
        topic.knowledge_document_id = document.id
    else:
        document.title = f"客服确认：{topic.canonical_question[:80]}"
        document.content = _document_content(topic)
        document.is_active = False
        document.updated_at = now
    db.add(
        AuditLog(
            tenant_id=user.tenant_id,
            user_id=user.id,
            action="knowledge.learning_candidate_created",
            entity_type="knowledge_learning_topic",
            entity_id=str(topic.id),
            details={
                "conversation_id": conversation_id,
                "customer_message_id": event.customer_message_id,
                "agent_message_id": agent_message.id,
                "knowledge_document_id": document.id,
                "occurrence_count": topic.occurrence_count,
            },
        )
    )
    _clear_retrieval_cache(db)
    db.flush()
    return topic


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return -1.0
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return numerator / denominator if denominator else -1.0


def retrieve_learned_documents(
    db: Session,
    tenant_id: int,
    query: str,
    *,
    limit: int = 3,
) -> list[Document]:
    """Return only high-confidence staff-confirmed answers for similar questions."""

    normalized_query = normalize_learning_question(query)
    if not normalized_query:
        return []
    cache = db.info.setdefault(_CACHE_KEY, {})
    cache_key = (tenant_id, normalized_query, limit)
    if cache_key in cache:
        return list(cache[cache_key])

    topics = db.scalars(
        select(KnowledgeLearningTopic)
        .where(
            KnowledgeLearningTopic.tenant_id == tenant_id,
            KnowledgeLearningTopic.status == "approved",
            KnowledgeLearningTopic.reviewed_at.is_not(None),
            KnowledgeLearningTopic.answer != "",
            KnowledgeLearningTopic.knowledge_document_id.is_not(None),
        )
        .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeLearningTopic.knowledge_document_id)
        .where(KnowledgeDocument.is_active.is_(True))
        .order_by(KnowledgeLearningTopic.last_seen_at.desc())
        .limit(500)
    ).all()
    if not topics:
        cache[cache_key] = []
        return []

    document_ids = [
        topic.knowledge_document_id
        for topic in topics
        if topic.knowledge_document_id is not None
    ]
    chunks = db.scalars(
        select(KnowledgeChunk).where(KnowledgeChunk.document_id.in_(document_ids))
    ).all()
    chunks_by_document: dict[int, list[KnowledgeChunk]] = {}
    for chunk in chunks:
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
    query_vectors: dict[str, list[float] | None] = {}
    for chunk in chunks:
        if chunk.embedding_model not in query_vectors:
            query_vectors[chunk.embedding_model] = embed_query(
                query,
                chunk.embedding_model,
            )

    matches: list[tuple[float, float, float, KnowledgeLearningTopic]] = []
    for topic in topics:
        lexical = question_similarity(query, topic.canonical_question)
        semantic = -1.0
        for chunk in chunks_by_document.get(topic.knowledge_document_id or 0, []):
            query_vector = query_vectors.get(chunk.embedding_model)
            if query_vector:
                semantic = max(semantic, _cosine_similarity(query_vector, chunk.embedding))
        exact = normalized_query == normalize_learning_question(topic.canonical_question)
        if not (
            exact
            or lexical >= _LEARNED_LEXICAL_THRESHOLD
            or semantic >= _LEARNED_SEMANTIC_THRESHOLD
        ):
            continue
        score = 1.0 if exact else max(lexical, semantic)
        matches.append((score, lexical, semantic, topic))
    matches.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

    results = [
        Document(
            page_content=_document_content(topic),
            metadata={
                "document_id": topic.knowledge_document_id or 0,
                "title": f"客服确认：{topic.canonical_question[:80]}",
                "source": f"{LEARNING_SOURCE_PREFIX}{topic.id}",
                "source_url": "",
                "page_title": "客服纠错学习",
                "section_path": "客服确认的标准回答",
                "source_updated_at": topic.updated_at.isoformat(),
                "source_type": LEARNING_CATEGORY,
                "learning_topic_id": topic.id,
                "confirmed_answer": topic.answer,
                "occurrence_count": topic.occurrence_count,
                "similarity": round(semantic, 4),
                "bm25_score": round(lexical, 4),
                "retrieval_score": round(score, 4),
                "reranker": "staff_confirmed_learning_v1",
            },
        )
        for score, lexical, semantic, topic in matches[:limit]
    ]
    cache[cache_key] = list(results)
    return results


def has_reliable_learned_answer(db: Session, tenant_id: int, query: str) -> bool:
    return bool(retrieve_learned_documents(db, tenant_id, query, limit=1))


__all__ = [
    "LEARNING_CATEGORY",
    "capture_unresolved_question",
    "has_reliable_learned_answer",
    "learn_from_agent_reply",
    "normalize_learning_question",
    "question_similarity",
    "retrieve_learned_documents",
]
