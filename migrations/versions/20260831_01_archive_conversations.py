"""Add reversible conversation archiving.

Revision ID: 20260831_01
Revises: 20260828_02
Create Date: 2026-08-31
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260831_01"
down_revision = "20260828_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {str(item["name"]) for item in inspector.get_columns("conversations")}
    if "archived_at" not in columns:
        op.add_column(
            "conversations",
            sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        )

    inspector = sa.inspect(bind)
    indexes = {str(item["name"]) for item in inspector.get_indexes("conversations")}
    if "ix_conversation_tenant_archived_updated" not in indexes:
        op.create_index(
            "ix_conversation_tenant_archived_updated",
            "conversations",
            ["tenant_id", "archived_at", "updated_at"],
            unique=False,
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    indexes = {str(item["name"]) for item in inspector.get_indexes("conversations")}
    if "ix_conversation_tenant_archived_updated" in indexes:
        op.drop_index("ix_conversation_tenant_archived_updated", table_name="conversations")

    inspector = sa.inspect(bind)
    columns = {str(item["name"]) for item in inspector.get_columns("conversations")}
    if "archived_at" in columns:
        op.drop_column("conversations", "archived_at")
