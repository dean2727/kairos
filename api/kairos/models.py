"""Pydantic domain models — the single source of truth for entity shapes.

These models cross the repository boundary (never ORM rows), and their JSON
Schema is what the frontend's TypeScript types are generated from.

Standing rules encoded here:
    - Feature values always carry a reliability weight, never a bare scalar.
    - Precision decomposes by provenance channel and channels never merge.
"""

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

EMBEDDING_DIM = 384  # bge-small; fixed in the schema, see migration.

# Canonical arm list (Phase 1 contract). Sensei corpus, gate, and bandit all
# import this — never redefine it locally.
# Says nothing and keeps listening; only offered where Kairos ends the turn.
HOLD_SILENCE = "hold_silence"

ARMS = (
    "comply",
    "clarify",
    "socratic",
    "show_reasoning",
    "push_back",
    "admit_ignorance",
    HOLD_SILENCE,
)


def _utcnow() -> datetime:
    """Return the current UTC timestamp.

    Returns:
        Timezone-aware ``datetime`` in UTC.

    Raises:
        OSError: If the system clock is unavailable (effectively never).
    """
    return datetime.now(UTC)


class ProvenanceChannel(StrEnum):
    """Where a piece of evidence about the user came from."""

    BEHAVIORAL = "behavioral"
    STATED = "stated"
    USER_CONFIRMED = "user_confirmed"


class CommitmentStatus(StrEnum):
    """Where a commitment-shaped fact stands against the tape."""

    KEPT = "kept"
    BROKEN = "broken"
    OPEN = "open"


class DecisionKind(StrEnum):
    """What prompted a trace row.

    A row is no longer always "the person said something": a lookup result
    landing is also a point where Kairos decides what to say.
    """

    UTTERANCE = "utterance"
    ASYNC_RESULT = "async_result"


class ChannelPrecision(BaseModel):
    """Precision decomposed by provenance channel — channels never merge.

    Behavioral evidence caps effective precision on tape-checkable claims;
    first-person channels cannot raise confidence unchecked (standing rule 6).
    """

    model_config = ConfigDict(frozen=True)

    behavioral: float = 0.0
    stated: float = 0.0
    user_confirmed: float = 0.0


class FeatureValue(BaseModel):
    """A single feature reading: value plus how much to trust it."""

    model_config = ConfigDict(frozen=True)

    value: float
    reliability: float = 1.0


class User(BaseModel):
    """A Kairos user.

    Attributes:
        id: Primary key; every per-user table points at this.
        created_at: When the row was minted.
        google_sub: Google's stable subject claim, the lookup key for a
            returning account. ``None`` for rows minted before SSO.
        email: Google account email, shown in the signed-in UI.
        display_name: Google profile name, if the account exposes one.
        picture_url: Google avatar URL, if the account exposes one.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    created_at: datetime = Field(default_factory=_utcnow)
    google_sub: str | None = None
    email: str | None = None
    display_name: str | None = None
    picture_url: str | None = None


class ArmPosterior(BaseModel):
    """Per-user, per-arm Bayesian linear posterior (the loaded dice).

    Mean and covariance are over the feature map phi(x, a). Error bars shrink
    on demonstrated accuracy only — never on elapsed time (standing rule 2).
    """

    mean: list[float]
    covariance: list[list[float]]
    observation_count: int = 0
    updated_at: datetime = Field(default_factory=_utcnow)


class Trace(BaseModel):
    """One turn's full decision record — the most important row in the system.

    Written half at decision time (features, draws, arm) and appended to as
    downstream signals land. The night shift reads nothing else.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    user_id: uuid.UUID
    session_id: uuid.UUID
    turn_index: int
    # Empty on an ``async_result`` row: nobody spoke, a lookup came back.
    transcript: str
    decision_kind: DecisionKind = DecisionKind.UTTERANCE
    raw_features: dict[str, FeatureValue] = Field(default_factory=dict)
    calibrated_features: dict[str, FeatureValue] = Field(default_factory=dict)
    # Signal -> calibrator version, so a night refit stays attributable to the
    # curve that produced the numbers the bandit actually drew on.
    calibration_versions: dict[str, str] = Field(default_factory=dict)
    gated_arms: list[str] = Field(default_factory=list)
    draws: dict[str, float] = Field(default_factory=dict)
    chosen_arm: str | None = None
    corpus_hash: str | None = None
    response: str | None = None
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)


class ConversationSummary(BaseModel):
    """One conversation on the tape, as an entry in a list.

    Attributes:
        session_id: The conversation's id.
        started_at: When its first row was written.
        last_at: When its newest row was written.
        turns: How many times the person spoke in it.
        opening: The first thing the person said, as its title.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    started_at: datetime
    last_at: datetime
    turns: int
    opening: str


class Signal(BaseModel):
    """A behavioral event keyed to a trace (rephrase, barge-in, completion...)."""

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    trace_id: uuid.UUID
    user_id: uuid.UUID
    detector: str
    payload: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)


class DigestFact(BaseModel):
    """Layer-1 memory: an atomic, attested claim re-derived nightly from the tape.

    ``commitment_status`` is set only on commitment-shaped facts; a ``BROKEN``
    status is what lets the constitution gate see ``broken_commitment``.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    user_id: uuid.UUID
    text: str
    embedding: list[float] | None = None
    context_embedding: list[float] | None = None
    verifiable_by_tape: bool = False
    precision: ChannelPrecision = Field(default_factory=ChannelPrecision)
    commitment_status: CommitmentStatus | None = None
    disputed: bool = False
    # A confirm that conflicts with the tape surfaces here instead of
    # averaging into precision (N13: "surface, don't average").
    tension: str | None = None
    supporting_trace_ids: list[uuid.UUID] = Field(default_factory=list)
    last_attested_at: datetime = Field(default_factory=_utcnow)
    created_at: datetime = Field(default_factory=_utcnow)


class TraitException(BaseModel):
    """A visible if-then carve-out on a trait ("...except money topics")."""

    model_config = ConfigDict(frozen=True)

    context: str
    direction: str
    supporting_fact_ids: list[uuid.UUID] = Field(default_factory=list)
    user_attested: bool = False


class Trait(BaseModel):
    """Layer-2 memory: a conditioned tendency with exceptions and evidence scope.

    Precision is weighted by context diversity, not raw fact count; applying a
    trait outside ``evidence_scope`` incurs an out-of-scope discount.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    user_id: uuid.UUID
    dimension: str
    base_tendency: str
    exceptions: list[TraitException] = Field(default_factory=list)
    evidence_scope: list[str] = Field(default_factory=list)
    precision: ChannelPrecision = Field(default_factory=ChannelPrecision)
    supporting_fact_ids: list[uuid.UUID] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)


class Narrative(BaseModel):
    """Layer-3 memory: cited free-text synthesis. Conditions expression only —
    never fed to the readers (standing rule 9)."""

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    user_id: uuid.UUID
    text: str
    cited_trait_ids: list[uuid.UUID] = Field(default_factory=list)
    cited_fact_ids: list[uuid.UUID] = Field(default_factory=list)
    version: int = 1
    created_at: datetime = Field(default_factory=_utcnow)


class MirrorActionKind(StrEnum):
    """What the user did to a memory item in the Mirror."""

    CONFIRM = "confirm"
    CONTEST = "contest"
    ANNOTATE = "annotate"


class MirrorAction(BaseModel):
    """One Mirror edit, kept append-only so nightly re-derivation can replay it.

    Digests are replaced wholesale every run (standing rule 4); the negotiated
    record survives because actions target *content* (fact embedding, trait
    dimension), not row ids, and are re-applied onto each fresh derivation.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    user_id: uuid.UUID
    kind: MirrorActionKind
    fact_text: str | None = None
    fact_embedding: list[float] | None = None
    dimension: str | None = None
    # Annotate: the parsed if-then {"context": ..., "direction": ...}.
    payload: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)


class RefreshStatus(StrEnum):
    """Where one Mirror refresh (a digest run) currently stands."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class MirrorRefresh(BaseModel):
    """One digest run for one user, however it was triggered.

    ``started_at`` is the availability cutoff: traces created after it were
    not part of the run, so their arrival is what re-offers the refresh.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    user_id: uuid.UUID
    status: RefreshStatus = RefreshStatus.RUNNING
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: datetime | None = None


class DetectorReliability(BaseModel):
    """Audited trust score for a tier-2 behavioral detector."""

    detector: str
    reliability: float = 1.0
    updated_at: datetime = Field(default_factory=_utcnow)
