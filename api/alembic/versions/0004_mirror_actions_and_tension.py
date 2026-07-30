"""The Mirror's write path (N13).

``digest_facts.tension`` holds a surfaced claim-vs-tape conflict (a confirm
that the tape contradicts is surfaced, never averaged). ``mirror_actions`` is
the append-only edit log the nightly re-derivation replays, so confirm /
contest / annotate survive the wholesale digest replacement.

Revision ID: 0004
Revises: 0003
Create Date: 2026-07-30
"""

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_EMBEDDING_DIM = 384  # mirrors kairos.models.EMBEDDING_DIM


def upgrade() -> None:
    """Add ``digest_facts.tension`` and the ``mirror_actions`` table.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If ``digest_facts`` is absent or the
            objects already exist.
    """
    op.add_column("digest_facts", sa.Column("tension", sa.Text(), nullable=True))
    op.create_table(
        "mirror_actions",
        sa.Column("id", sa.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id", sa.UUID(as_uuid=True), sa.ForeignKey("users.id"), index=True, nullable=False
        ),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("fact_text", sa.Text(), nullable=True),
        sa.Column("fact_embedding", Vector(_EMBEDDING_DIM), nullable=True),
        sa.Column("dimension", sa.String(128), nullable=True),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    """Drop ``mirror_actions`` and ``digest_facts.tension``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the objects are absent.
    """
    op.drop_table("mirror_actions")
    op.drop_column("digest_facts", "tension")
