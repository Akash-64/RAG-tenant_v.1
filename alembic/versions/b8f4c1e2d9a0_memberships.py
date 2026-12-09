"""multi-org memberships table and backfill from users

Revision ID: b8f4c1e2d9a0
Revises: a7e2c5d9b3f4
Create Date: 2026-12-09

Expand-only: adds `memberships` (user_id, tenant_id, role) and copies each
existing user's current tenant_id + role into it, keeping User.tenant_id and
User.role intact for gradual migration.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "b8f4c1e2d9a0"
down_revision: Union[str, Sequence[str], None] = "a7e2c5d9b3f4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "memberships",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("tenant_id", sa.Integer(), sa.ForeignKey("tenants.id"), nullable=False),
        sa.Column("role", sa.String(10), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("user_id", "tenant_id", name="uq_membership_user_tenant"),
        sa.CheckConstraint("role IN ('owner','admin','editor','viewer')", name="ck_memberships_role"),
    )
    op.create_index("ix_memberships_user_id", "memberships", ["user_id"])
    op.create_index("ix_memberships_tenant_id", "memberships", ["tenant_id"])

    op.execute(
        "INSERT INTO memberships (user_id, tenant_id, role, created_at) "
        "SELECT id, tenant_id, role, created_at FROM users"
    )

    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON memberships TO rag_app")
    op.execute("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO rag_app")


def downgrade() -> None:
    op.drop_index("ix_memberships_tenant_id", table_name="memberships")
    op.drop_index("ix_memberships_user_id", table_name="memberships")
    op.drop_table("memberships")
