"""Request and response models for the Mirror endpoints (N13).

Like the session schemas, these are the single source of truth for the
browser: the frontend's TypeScript is generated from their JSON Schema.
Two laws of the Mirror are encoded in the shapes: nothing renders without a
provenance-decomposed precision, and every claim carries its way back to the
tape (``supporting_trace_ids``).
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class MirrorPrecision(BaseModel):
    """Per-channel precision as rendered — channels never merge.

    Attributes:
        behavioral: What the tape's behavior supports.
        stated: What the user has said in conversation.
        user_confirmed: What the user has confirmed in the Mirror.
    """

    model_config = ConfigDict(frozen=True)

    behavioral: float
    stated: float
    user_confirmed: float


class MirrorFact(BaseModel):
    """One digest fact as the Mirror renders it.

    Attributes:
        id: Fact id (valid until the next nightly re-derivation).
        text: The claim.
        verifiable_by_tape: Whether the tape can check this claim.
        precision: Per-channel confidence weights.
        commitment_status: ``kept`` / ``broken`` / ``open`` on
            commitment-shaped facts, else null.
        disputed: Whether the user has contested it.
        tension: A surfaced claim-vs-tape conflict, if a confirm collided
            with the record.
        supporting_trace_ids: The tape rows behind the claim.
        last_attested_at: When evidence last touched this fact.
    """

    model_config = ConfigDict(frozen=True)

    id: uuid.UUID
    text: str
    verifiable_by_tape: bool
    precision: MirrorPrecision
    commitment_status: str | None = None
    disputed: bool
    tension: str | None = None
    supporting_trace_ids: list[uuid.UUID] = Field(default_factory=list)
    last_attested_at: datetime


class MirrorException(BaseModel):
    """One if-then carve-out on a trait.

    Attributes:
        context: The situation the exception covers.
        direction: How the tendency adjusts there.
        user_attested: True when the user supplied it as an annotation — a
            hypothesis the tape is still testing.
    """

    model_config = ConfigDict(frozen=True)

    context: str
    direction: str
    user_attested: bool


class MirrorTrait(BaseModel):
    """One conditioned trait as the Mirror renders it.

    Attributes:
        id: Trait id (valid until the next nightly re-derivation).
        dimension: The tendency's name.
        base_tendency: The tendency in plain words.
        exceptions: Visible if-then carve-outs.
        evidence_scope: Contexts the evidence actually covers.
        precision: Per-channel confidence weights (diversity-weighted).
        supporting_fact_ids: The facts behind the tendency.
    """

    model_config = ConfigDict(frozen=True)

    id: uuid.UUID
    dimension: str
    base_tendency: str
    exceptions: list[MirrorException] = Field(default_factory=list)
    evidence_scope: list[str] = Field(default_factory=list)
    precision: MirrorPrecision
    supporting_fact_ids: list[uuid.UUID] = Field(default_factory=list)


class MirrorNarrative(BaseModel):
    """The narrative synthesis, expression-only.

    Attributes:
        text: The cited free-text profile.
        version: Monotonic derivation version.
        created_at: When this version was derived.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    version: int
    created_at: datetime


class MirrorDie(BaseModel):
    """One arm's posterior summarized for the dice board.

    Attributes:
        arm: The move's name.
        mean: Posterior mean at a neutral turn (the bias term).
        stdev: Posterior standard deviation at the same point — the visible
            error bar, which narrows on demonstrated accuracy only.
        observation_count: How many outcomes have updated this die.
    """

    model_config = ConfigDict(frozen=True)

    arm: str
    mean: float
    stdev: float
    observation_count: int


class MirrorResponse(BaseModel):
    """Everything the Mirror page renders.

    Attributes:
        facts: The digest facts, most recently attested first.
        traits: The conditioned traits, strongest first.
        narrative: The latest narrative, if one has been derived.
        dice: One posterior summary per arm the user has data for.
    """

    model_config = ConfigDict(frozen=True)

    facts: list[MirrorFact] = Field(default_factory=list)
    traits: list[MirrorTrait] = Field(default_factory=list)
    narrative: MirrorNarrative | None = None
    dice: list[MirrorDie] = Field(default_factory=list)


class AnnotateRequest(BaseModel):
    """The user's free-text annotation on a trait.

    Attributes:
        text: The annotation in the user's own words; parsed at ingest into a
            structured if-then exception.
    """

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1, max_length=500)


class TapeExcerpt(BaseModel):
    """One tape row backing a claim.

    Attributes:
        transcript: What the user said that turn.
        response: What Kairos said back, if the turn completed.
        created_at: When the turn happened.
    """

    model_config = ConfigDict(frozen=True)

    transcript: str
    response: str | None = None
    created_at: datetime


class TapeResponse(BaseModel):
    """The tape excerpts behind one fact.

    Attributes:
        excerpts: The supporting turns, oldest first.
    """

    model_config = ConfigDict(frozen=True)

    excerpts: list[TapeExcerpt] = Field(default_factory=list)


class MirrorRefreshState(BaseModel):
    """Where the user-controlled refresh stands, as the Mirror renders it.

    Attributes:
        running: A digest is in flight; the page shows the processing note
            and polls until this clears.
        available: The tape has grown past the last successful run and no
            conversation is live — the refresh button shows only when true.
        last_refreshed_at: When memory last caught up with the tape, if ever.
    """

    model_config = ConfigDict(frozen=True)

    running: bool
    available: bool
    last_refreshed_at: datetime | None = None
