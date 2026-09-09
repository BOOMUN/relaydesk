"""Add durable authentication security audit events.

Revision ID: 20260902_01
Revises: 20260831_02
Create Date: 2026-09-02
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260902_01"
down_revision = "20260831_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from backend.app import models  # noqa: F401
    from backend.app.database import Base

    Base.metadata.tables["auth_security_events"].create(
        bind=op.get_bind(),
        checkfirst=True,
    )


def downgrade() -> None:
    bind = op.get_bind()
    if "auth_security_events" in set(sa.inspect(bind).get_table_names()):
        op.drop_table("auth_security_events")
