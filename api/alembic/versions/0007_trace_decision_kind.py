"""Record what prompted each trace row.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-29
"""

import sqlalchemy as sa

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``traces.decision_kind``; every existing row was an utterance.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the ``traces`` table is absent or
            the column already exists.
    """
    op.add_column(
        "traces",
        sa.Column("decision_kind", sa.String(32), nullable=False, server_default="utterance"),
    )


def downgrade() -> None:
    """Drop ``traces.decision_kind``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the column is absent.
    """
    op.drop_column("traces", "decision_kind")
