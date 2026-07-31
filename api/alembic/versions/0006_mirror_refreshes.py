"""Per-user record of Mirror refreshes (digest runs).

The UI's refresh button shows only when the tape has grown past the last
successful run, so every run — nightly or user-triggered — writes a row here.

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-30
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``mirror_refreshes`` and its per-user recency index.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If ``users`` is absent or the objects
            already exist.
    """
    op.create_table(
        "mirror_refreshes",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    # Every read is "the user's latest", so index recency directly.
    op.create_index(
        "ix_mirror_refreshes_user_started",
        "mirror_refreshes",
        ["user_id", sa.text("started_at DESC")],
    )


def downgrade() -> None:
    """Drop ``mirror_refreshes``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the table is already absent.
    """
    op.drop_index("ix_mirror_refreshes_user_started", table_name="mirror_refreshes")
    op.drop_table("mirror_refreshes")
