"""SQLAlchemy ORM table definitions mirroring the Pydantic domain models.

These classes exist only for storage; nothing above the repository layer ever
sees them. Precision channels are stored as discrete columns (not JSONB) so
they can never be silently merged, and so they stay queryable/indexable.
"""

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from kairos.models import EMBEDDING_DIM


class Base(DeclarativeBase):
    """Declarative base for all Kairos tables."""


class UserRow(Base):
    """A Kairos user, identified by their Google account once signed in."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Nullable: rows minted before SSO have no subject. Uniqueness is enforced
    # by a partial index (see migration 0005), not a column constraint.
    google_sub: Mapped[str | None] = mapped_column(Text, nullable=True)
    email: Mapped[str | None] = mapped_column(Text, nullable=True)
    display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    picture_url: Mapped[str | None] = mapped_column(Text, nullable=True)


class ThetaRow(Base):
    """Per-user, per-arm posterior parameters (the loaded dice)."""

    __tablename__ = "theta"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), primary_key=True
    )
    arm: Mapped[str] = mapped_column(String(64), primary_key=True)
    # mean, covariance, observation_count as one JSONB document — always
    # read/written whole by the bandit, never queried by part.
    posterior: Mapped[dict] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class TraceRow(Base):
    """One turn's full decision record."""

    __tablename__ = "traces"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), index=True)
    turn_index: Mapped[int] = mapped_column(Integer)
    decision_kind: Mapped[str] = mapped_column(String(32), default="utterance")
    transcript: Mapped[str] = mapped_column(Text)
    raw_features: Mapped[dict] = mapped_column(JSONB, default=dict)
    calibrated_features: Mapped[dict] = mapped_column(JSONB, default=dict)
    calibration_versions: Mapped[dict] = mapped_column(JSONB, default=dict)
    gated_arms: Mapped[list] = mapped_column(JSONB, default=list)
    draws: Mapped[dict] = mapped_column(JSONB, default=dict)
    chosen_arm: Mapped[str | None] = mapped_column(String(64), nullable=True)
    corpus_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    response: Mapped[str | None] = mapped_column(Text, nullable=True)
    stage_latency_ms: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class SignalRow(Base):
    """A behavioral event keyed to a trace."""

    __tablename__ = "signals"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    trace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("traces.id"), index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    detector: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DigestFactRow(Base):
    """Layer-1 memory: an atomic, attested claim."""

    __tablename__ = "digest_facts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    text: Mapped[str] = mapped_column(Text)
    embedding = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    context_embedding = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    verifiable_by_tape: Mapped[bool] = mapped_column(Boolean, default=False)
    precision_behavioral: Mapped[float] = mapped_column(Float, default=0.0)
    precision_stated: Mapped[float] = mapped_column(Float, default=0.0)
    precision_user_confirmed: Mapped[float] = mapped_column(Float, default=0.0)
    commitment_status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    disputed: Mapped[bool] = mapped_column(Boolean, default=False)
    tension: Mapped[str | None] = mapped_column(Text, nullable=True)
    supporting_trace_ids: Mapped[list] = mapped_column(JSONB, default=list)
    last_attested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class TraitRow(Base):
    """Layer-2 memory: a conditioned tendency with exceptions and scope."""

    __tablename__ = "traits"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    dimension: Mapped[str] = mapped_column(String(128))
    base_tendency: Mapped[str] = mapped_column(Text)
    exceptions: Mapped[list] = mapped_column(JSONB, default=list)
    evidence_scope: Mapped[list] = mapped_column(JSONB, default=list)
    precision_behavioral: Mapped[float] = mapped_column(Float, default=0.0)
    precision_stated: Mapped[float] = mapped_column(Float, default=0.0)
    precision_user_confirmed: Mapped[float] = mapped_column(Float, default=0.0)
    supporting_fact_ids: Mapped[list] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class NarrativeRow(Base):
    """Layer-3 memory: cited free-text synthesis, expression-only."""

    __tablename__ = "narratives"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    text: Mapped[str] = mapped_column(Text)
    cited_trait_ids: Mapped[list] = mapped_column(JSONB, default=list)
    cited_fact_ids: Mapped[list] = mapped_column(JSONB, default=list)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MirrorActionRow(Base):
    """One Mirror edit (confirm/contest/annotate), append-only for replay."""

    __tablename__ = "mirror_actions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    kind: Mapped[str] = mapped_column(String(16))
    fact_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    fact_embedding = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    dimension: Mapped[str | None] = mapped_column(String(128), nullable=True)
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MirrorRefreshRow(Base):
    """One digest run for one user, however it was triggered."""

    __tablename__ = "mirror_refreshes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), index=True
    )
    status: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DetectorReliabilityRow(Base):
    """Audited trust score for a tier-2 behavioral detector."""

    __tablename__ = "detector_reliability"

    detector: Mapped[str] = mapped_column(String(64), primary_key=True)
    reliability: Mapped[float] = mapped_column(Float, default=1.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
