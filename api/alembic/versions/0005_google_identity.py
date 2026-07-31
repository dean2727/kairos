"""Google SSO identity on ``users``.

``google_sub`` is Google's stable subject claim and the lookup key for a
returning account; it is nullable so the anonymous rows minted before SSO keep
their history, and unique only where present.

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-30
"""

import sqlalchemy as sa

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the Google identity columns and the partial unique index.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If ``users`` is absent or the objects
            already exist.
    """
    op.add_column("users", sa.Column("google_sub", sa.Text(), nullable=True))
    op.add_column("users", sa.Column("email", sa.Text(), nullable=True))
    op.add_column("users", sa.Column("display_name", sa.Text(), nullable=True))
    op.add_column("users", sa.Column("picture_url", sa.Text(), nullable=True))
    # Partial: pre-SSO rows have no subject and must not collide on NULL.
    op.create_index(
        "ix_users_google_sub",
        "users",
        ["google_sub"],
        unique=True,
        postgresql_where=sa.text("google_sub IS NOT NULL"),
    )


def downgrade() -> None:
    """Drop the Google identity columns and index.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the objects are already absent.
    """
    op.drop_index("ix_users_google_sub", table_name="users")
    op.drop_column("users", "picture_url")
    op.drop_column("users", "display_name")
    op.drop_column("users", "email")
    op.drop_column("users", "google_sub")
