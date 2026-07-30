"""Record which calibration curve produced each traced feature.

Revision ID: 0002
Revises: 0001
Create Date: 2026-07-30
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``traces.calibration_versions``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the ``traces`` table is absent or
            the column already exists.
    """
    op.add_column(
        "traces",
        sa.Column("calibration_versions", JSONB, nullable=False, server_default=sa.text("'{}'")),
    )


def downgrade() -> None:
    """Drop ``traces.calibration_versions``.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the column is absent.
    """
    op.drop_column("traces", "calibration_versions")
