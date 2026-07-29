"""Initial schema: users, theta, traces, signals, memory layers, detector reliability.

Revision ID: 0001
Revises:
Create Date: 2026-07-29
"""

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# bge-small embedding width; must match kairos.models.EMBEDDING_DIM.
EMBEDDING_DIM = 384


def upgrade() -> None:
    """Apply the initial schema.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If the pgvector extension is not
            installable (missing from the server) or a table already exists.
    """
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "users",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "theta",
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), primary_key=True),
        sa.Column("arm", sa.String(64), primary_key=True),
        sa.Column("posterior", JSONB, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "traces",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("session_id", UUID(as_uuid=True), nullable=False),
        sa.Column("turn_index", sa.Integer, nullable=False),
        sa.Column("transcript", sa.Text, nullable=False),
        sa.Column("raw_features", JSONB, nullable=False),
        sa.Column("calibrated_features", JSONB, nullable=False),
        sa.Column("gated_arms", JSONB, nullable=False),
        sa.Column("draws", JSONB, nullable=False),
        sa.Column("chosen_arm", sa.String(64), nullable=True),
        sa.Column("corpus_hash", sa.String(64), nullable=True),
        sa.Column("response", sa.Text, nullable=True),
        sa.Column("stage_latency_ms", JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_traces_user_id", "traces", ["user_id"])
    op.create_index("ix_traces_session_id", "traces", ["session_id"])
    op.create_index("ix_traces_created_at", "traces", ["created_at"])

    op.create_table(
        "signals",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("trace_id", UUID(as_uuid=True), sa.ForeignKey("traces.id"), nullable=False),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("detector", sa.String(64), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_signals_trace_id", "signals", ["trace_id"])
    op.create_index("ix_signals_user_id", "signals", ["user_id"])
    op.create_index("ix_signals_detector", "signals", ["detector"])

    op.create_table(
        "digest_facts",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("context_embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("verifiable_by_tape", sa.Boolean, nullable=False),
        sa.Column("precision_behavioral", sa.Float, nullable=False),
        sa.Column("precision_stated", sa.Float, nullable=False),
        sa.Column("precision_user_confirmed", sa.Float, nullable=False),
        sa.Column("disputed", sa.Boolean, nullable=False),
        sa.Column("supporting_trace_ids", JSONB, nullable=False),
        sa.Column("last_attested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_digest_facts_user_id", "digest_facts", ["user_id"])

    op.create_table(
        "traits",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("dimension", sa.String(128), nullable=False),
        sa.Column("base_tendency", sa.Text, nullable=False),
        sa.Column("exceptions", JSONB, nullable=False),
        sa.Column("evidence_scope", JSONB, nullable=False),
        sa.Column("precision_behavioral", sa.Float, nullable=False),
        sa.Column("precision_stated", sa.Float, nullable=False),
        sa.Column("precision_user_confirmed", sa.Float, nullable=False),
        sa.Column("supporting_fact_ids", JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_traits_user_id", "traits", ["user_id"])

    op.create_table(
        "narratives",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("cited_trait_ids", JSONB, nullable=False),
        sa.Column("cited_fact_ids", JSONB, nullable=False),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_narratives_user_id", "narratives", ["user_id"])

    op.create_table(
        "detector_reliability",
        sa.Column("detector", sa.String(64), primary_key=True),
        sa.Column("reliability", sa.Float, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    """Drop the initial schema.

    Returns:
        None.

    Raises:
        sqlalchemy.exc.ProgrammingError: If tables are absent or in use.
    """
    op.drop_table("detector_reliability")
    op.drop_table("narratives")
    op.drop_table("traits")
    op.drop_table("digest_facts")
    op.drop_table("signals")
    op.drop_table("traces")
    op.drop_table("theta")
    op.drop_table("users")
