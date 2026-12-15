"""Persist native completion identities, ownership leases, and terminal receipts."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "1a7c8e5b02bd"
down_revision = "d936851f725a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "clip_handoffs",
        sa.Column("completion_id", sa.Uuid(), primary_key=True),
        sa.Column("clip_id", sa.Text(), nullable=False, unique=True),
        sa.Column("envelope", postgresql.JSONB(), nullable=False),
        sa.Column("local_path", sa.Text(), nullable=False),
        sa.Column("phase", sa.Text(), nullable=False),
        sa.Column("attempt_id", sa.Uuid()),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("retry_at", sa.DateTime(timezone=True)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "(phase = 'running' AND attempt_id IS NOT NULL AND lease_until IS NOT NULL) OR "
            "(phase IN ('pending', 'settled', 'deleted') AND attempt_id IS NULL AND lease_until IS NULL)",
            name="ck_clip_handoffs_owner",
        ),
        sa.CheckConstraint("phase = 'pending' OR retry_at IS NULL", name="ck_clip_handoffs_retry"),
    )


def downgrade() -> None:
    op.drop_table("clip_handoffs")
