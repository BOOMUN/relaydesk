"""Explicit, tenant-scoped publication of generalized customer support answers."""
import re

from sqlalchemy.orm import Session

from ..models import AuditLog, KnowledgeDocument, KnowledgeLearningTopic, User, utcnow
from .knowledge_ingestion import rebuild_document_chunks
from .knowledge_learning import _clear_retrieval_cache, _document_content


def review_learning_topic(db: Session, topic: KnowledgeLearningTopic, user: User, *,
                          decision: str, answer: str | None = None,
                          question: str | None = None, reason: str | None = None) -> None:
    if topic.tenant_id != user.tenant_id:
        raise ValueError("学习内容不属于当前租户。")
    document = db.get(KnowledgeDocument, topic.knowledge_document_id) if topic.knowledge_document_id else None
    if decision == "approved":
        final_answer = (answer if answer is not None else topic.answer).strip()
        final_question = (question if question is not None else topic.canonical_question).strip()
        if len(final_answer) < 2 or len(final_question) < 2:
            raise ValueError("请填写可通用的问题和答案。")
        if re.search(r"(?i)\bORD[-# ]?\w+|\b\d{8,}\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}", final_answer + "\n" + final_question):
            raise ValueError("请先去除订单号、电话号码或邮箱等客户个案信息。")
        if re.fullmatch(r"(?i)[\s，。！!]*(?:您好|你好|hello|hi|我来看看|我来处理|请稍等)[\s，。！!]*", final_answer):
            raise ValueError("问候或等待用语不能作为可复用的业务答案。")
        if document is None:
            raise ValueError("候选知识文档不存在。")
        topic.answer = final_answer
        topic.canonical_question = final_question
        topic.example_questions = [final_question]
        topic.summary = final_answer[:500]
        document.title = f"已审核客服知识：{final_question[:80]}"
        document.content = _document_content(topic)
        document.is_active = True
        document.updated_at = utcnow()
        rebuild_document_chunks(db, document)
        topic.rejection_reason = None
    elif decision == "rejected":
        if document:
            document.is_active = False
        topic.rejection_reason = (reason or "审核拒绝")[:1000]
    else:
        raise ValueError("无效的审核结果。")
    topic.status = decision
    topic.reviewed_by_user_id = user.id
    topic.reviewed_at = utcnow()
    topic.updated_at = utcnow()
    db.add(AuditLog(tenant_id=user.tenant_id, user_id=user.id,
                   action=f"knowledge.learning_{decision}", entity_type="knowledge_learning_topic",
                   entity_id=str(topic.id), details={"document_id": topic.knowledge_document_id}))
    _clear_retrieval_cache(db)
