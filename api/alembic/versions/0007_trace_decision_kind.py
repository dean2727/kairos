"""Distinguish utterance decisions from silence checkpoints.

Revision ID: 0007
Revises: 0006
Create Date: 2026-08-13
"""

import sqlalchemy as sa

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the decision-kind discriminator.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the column already exists.
    """
    op.add_column(
        "traces",
        sa.Column("decision_kind", sa.String(32), nullable=False, server_default="utterance"),
    )
    op.alter_column("traces", "decision_kind", server_default=None)


def downgrade() -> None:
    """Remove the decision-kind discriminator.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the column is absent.
    """
    op.drop_column("traces", "decision_kind")
