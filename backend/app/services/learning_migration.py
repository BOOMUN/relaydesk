"""Idempotently quarantine legacy automatic learning without deleting content."""
from sqlalchemy import text


def quarantine_unreviewed_learning(connection) -> None:
    connection.execute(text(
        "UPDATE knowledge_documents SET is_active = FALSE "
        "WHERE category = 'agent_learning' AND is_active = TRUE "
        "AND id NOT IN (SELECT knowledge_document_id FROM knowledge_learning_topics "
        "WHERE status = 'approved' AND reviewed_at IS NOT NULL "
        "AND knowledge_document_id IS NOT NULL)"
    ))
    connection.execute(text(
        "UPDATE knowledge_learning_topics SET status = 'pending_review' "
        "WHERE status = 'learned' AND reviewed_at IS NULL"
    ))
