"""Track where commitment-shaped facts stand against the tape.

A ``broken`` status is what lets the memory layer attest ``broken_commitment``
to the constitution gate (N12).

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-30
"""

import sqlalchemy as sa

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``digest_facts.commitment_status``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the ``digest_facts`` table is
            absent or the column already exists.
    """
    op.add_column(
        "digest_facts",
        sa.Column("commitment_status", sa.String(16), nullable=True),
    )


def downgrade() -> None:
    """Drop ``digest_facts.commitment_status``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the column is absent.
    """
    op.drop_column("digest_facts", "commitment_status")
