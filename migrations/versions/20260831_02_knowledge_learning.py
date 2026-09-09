"""Add staff-confirmed knowledge learning topics and events.

Revision ID: 20260831_02
Revises: 20260831_01
Create Date: 2026-08-31
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260831_02"
down_revision = "20260831_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from backend.app import models  # noqa: F401
    from backend.app.database import Base

    bind = op.get_bind()
    Base.metadata.tables["knowledge_learning_topics"].create(
        bind=bind,
        checkfirst=True,
    )
    Base.metadata.tables["knowledge_learning_events"].create(
        bind=bind,
        checkfirst=True,
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    if "knowledge_learning_events" in tables:
        op.drop_table("knowledge_learning_events")
    inspector = sa.inspect(bind)
    if "knowledge_learning_topics" in set(inspector.get_table_names()):
        op.drop_table("knowledge_learning_topics")
