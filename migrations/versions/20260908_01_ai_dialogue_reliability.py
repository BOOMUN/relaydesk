"""Review-only learned answers and recoverable webhook leases.

Revision ID: 20260908_01
Revises: 20260902_01
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20260908_01"
down_revision = "20260902_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    additions = {
        "channel_webhook_events": [
            sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
            sa.Column("lock_token", sa.String(64), nullable=True),
            sa.Column("error_code", sa.String(80), nullable=True),
            sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="5"),
        ],
        "knowledge_learning_topics": [
            sa.Column("reviewed_by_user_id", sa.Integer(), nullable=True),
            sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("rejection_reason", sa.Text(), nullable=True),
        ],
    }
    inspector = sa.inspect(bind)
    for table, columns in additions.items():
        existing = {column["name"] for column in inspector.get_columns(table)}
        for column in columns:
            if column.name not in existing:
                op.add_column(table, column)
    bind.execute(sa.text(
        "CREATE INDEX IF NOT EXISTS ix_channel_webhook_event_retry "
        "ON channel_webhook_events (status, next_attempt_at, id)"
    ))
    from backend.app.services.learning_migration import quarantine_unreviewed_learning
    quarantine_unreviewed_learning(bind)


def downgrade() -> None:
    # Additive fields and review decisions are intentionally retained. A code
    # rollback must not silently republish customer-specific learned replies.
    pass
