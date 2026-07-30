"""N12 acceptance check: digest -> conditioned traits -> narrative, mocked.

Run with no network and no database (LLM client mocked, embeddings stubbed,
repository in memory):

    cd api && uv run python scripts/verify_digest.py

Checks, per the N12 acceptance criteria:
    1. Facts re-derive deterministically from the tape, from scratch — a
       second run replaces (never appends) and produces identical content.
    2. The same claim attested across chunks merges: per-channel attestation
       counts accumulate and channels never merge with each other.
    3. A synthetic contradiction cluster produces a visible if-then exception;
       diffuse contradictions produce a precision haircut instead.
    4. A narrow-context trait shows lower precision than a diverse-context
       trait with equal fact count and equal per-fact strength.
    5. A change-point (recent evidence diverging from the full-history
       posterior) demotes pre-shift evidence to a widened prior.
    6. Retrieval passes precision alongside content, keeps the narrative out
       of the reader-facing fields (standing rule 9; the orchestrator-level
       proof lives in verify_orchestrator.py), attests broken_commitment only
       on relevant turns, and drops disputed facts.

The embedding stub preserves only text identity (identical texts collide,
distinct texts scatter), so fixtures use exact-match contexts/transcripts
where a real model would use semantic similarity.
"""

import asyncio
import logging
import sys
import uuid
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel

from kairos.logging_conf import setup_logging
from kairos.memory import MemoryStore, run_digest
from kairos.memory.facts import ExtractedFact, FactExtraction, FactWithContext
from kairos.memory.narrative import NarrativeDraft
from kairos.memory.settings import MemorySettings
from kairos.memory.traits import ProposedTrait, TraitContradiction, TraitReflection, derive_traits
from kairos.models import (
    ChannelPrecision,
    CommitmentStatus,
    DigestFact,
    Narrative,
    Signal,
    Trace,
    Trait,
)

logger = logging.getLogger(__name__)

_NOW = datetime(2026, 7, 30, 3, 0, tzinfo=UTC)
_USER_ID = uuid.uuid4()

# Session B's tape text carries this word, so the mock can tell chunks apart.
_SESSION_B_MARKER = "budget"

_GYM_COMMITMENT = "Committed to the gym three times a week and has been skipping"
_NARRATIVE_TEXT = "Trust him to face work decisions head-on; soften anything about money."

_SETTINGS = MemorySettings(
    KAIROS_DIGEST_CHUNK_TURNS=4,
    KAIROS_MEMORY_TOP_K_FACTS=20,
    KAIROS_MEMORY_TOP_K_TRAITS=10,
)


class VerificationError(Exception):
    """Raised when an acceptance condition does not hold."""


def _check(label: str, condition: bool) -> None:
    """Assert one acceptance condition.

    Args:
        label: Human-readable name of the check.
        condition: The condition that must hold.

    Raises:
        VerificationError: If the condition is false.
    """
    if not condition:
        raise VerificationError(f"check failed: {label}")
    logger.info("ok: %s", label)


def _fact(
    text: str,
    context: str,
    turns: list[int],
    channel: str = "stated",
    status: str = "none",
    verifiable: bool = False,
) -> ExtractedFact:
    """Build one canned extraction.

    Args:
        text: The fact text.
        context: Its context label.
        turns: Supporting turn numbers within the chunk.
        channel: Evidence channel.
        status: Commitment status label.
        verifiable: Tape-verifiability flag.

    Returns:
        The canned ``ExtractedFact``.

    Raises:
        pydantic.ValidationError: If a field is malformed.
    """
    return ExtractedFact(
        text=text,
        context=context,
        channel=channel,
        verifiable_by_tape=verifiable,
        commitment_status=status,
        supporting_turns=turns,
    )


# Chunk A (session A, turns 0-3): merged fact order starts here.
_EXTRACTION_A = FactExtraction(
    facts=[
        _fact(_GYM_COMMITMENT, "gym routine", [0, 1], status="broken", verifiable=True),  # 0
        _fact("Asked for the blunt version on a work decision", "work decisions", [2]),  # 1
        _fact("Welcomed a direct challenge about sleep", "sleep habits", [3]),  # 2
        _fact("Mentions gym goals unprompted", "gym routine", [0]),  # 3
        _fact("Frames progress in gym terms", "gym routine", [1]),  # 4
        _fact("Relates stress to missing the gym", "gym routine", [2]),  # 5
        _fact("Prefers short replies in email threads", "email tone", [3]),  # 6
    ]
)

# Chunk B (session B, turns 0-3): first fact re-attests fact 0 and merges.
_EXTRACTION_B = FactExtraction(
    facts=[
        _fact(_GYM_COMMITMENT, "gym routine", [0], status="broken", verifiable=True),  # -> 0
        _fact("Chose the direct answer when planning a trip", "trip planning", [1]),  # 7
        _fact("Asked to soften the tone when money came up", "money", [2]),  # 8
        _fact("Pulled back when challenged about spending", "money", [3]),  # 9
        _fact("Gets curt when traffic comes up", "driving", [0]),  # 10
    ]
)

_REFLECTION = TraitReflection(
    traits=[
        ProposedTrait(
            dimension="directness_preference",
            base_tendency="Prefers a direct challenge over reassurance",
            congruent_fact_indices=[1, 2, 7],
            contradictions=[
                TraitContradiction(fact_index=8, direction="wants a softer tone"),
                TraitContradiction(fact_index=9, direction="pulls back"),
            ],
        ),
        ProposedTrait(
            dimension="gym_preoccupation",
            base_tendency="Frames self-assessment around the gym",
            congruent_fact_indices=[3, 4, 5],
            contradictions=[],
        ),
        ProposedTrait(
            dimension="directness_preference_diffuse",
            base_tendency="Prefers a direct challenge over reassurance",
            congruent_fact_indices=[1, 2, 7],
            contradictions=[
                TraitContradiction(fact_index=6, direction="keeps it brisk"),
                TraitContradiction(fact_index=10, direction="gets curt"),
            ],
        ),
    ]
)

_DRAFT = NarrativeDraft(text=_NARRATIVE_TEXT, cited_trait_indices=[0], cited_fact_indices=[0, 1])


class MockDigestClient:
    """Canned-response digest LLM client that records every prompt it sees."""

    def __init__(self, reflection: TraitReflection = _REFLECTION) -> None:
        """Start with an empty prompt log.

        Args:
            reflection: The trait reflection to return.

        Raises:
            TypeError: Never.
        """
        self.reflection = reflection
        self.prompts: list[tuple[str, str]] = []

    async def complete_structured(
        self, prompt: str, response_model: type[BaseModel], call_name: str
    ) -> BaseModel:
        """Return a canned structured reply for the requested schema.

        Args:
            prompt: Rendered prompt; recorded for assertions.
            response_model: Expected reply schema.
            call_name: Digest call name.

        Returns:
            A valid instance of ``response_model``.

        Raises:
            VerificationError: If an unexpected schema is requested.
        """
        self.prompts.append((call_name, prompt))
        if response_model is FactExtraction:
            return _EXTRACTION_B if _SESSION_B_MARKER in prompt else _EXTRACTION_A
        if response_model is TraitReflection:
            return self.reflection
        if response_model is NarrativeDraft:
            return _DRAFT
        raise VerificationError(f"unexpected response model: {response_model}")


class FakeRepository:
    """In-memory stand-in for the slice of ``Repository`` the digest uses."""

    def __init__(self, traces: list[Trace], signals: list[Signal]) -> None:
        """Seed the tape.

        Args:
            traces: The user's traces.
            signals: The user's signals.

        Raises:
            TypeError: Never.
        """
        self.traces = traces
        self.signals = signals
        self.facts: list[DigestFact] = []
        self.traits: list[Trait] = []
        self.narratives: list[Narrative] = []
        self.fact_replacements = 0

    async def get_traces(
        self, user_id: uuid.UUID, session_id: uuid.UUID | None = None, limit: int = 100
    ) -> list[Trace]:
        """Return the seeded tape, newest first (as the real store does).

        Args:
            user_id: The user's id (single-user fake; ignored).
            session_id: Optional session filter (unused here).
            limit: Maximum rows returned.

        Returns:
            The traces, newest first.

        Raises:
            TypeError: Never.
        """
        ordered = sorted(self.traces, key=lambda trace: trace.created_at, reverse=True)
        return ordered[:limit]

    async def get_user_signals(self, user_id: uuid.UUID) -> list[Signal]:
        """Return the seeded signals.

        Args:
            user_id: The user's id (ignored).

        Returns:
            The signals, oldest first.

        Raises:
            TypeError: Never.
        """
        return list(self.signals)

    async def replace_digest_facts(self, user_id: uuid.UUID, facts: list[DigestFact]) -> None:
        """Replace the stored fact set wholesale.

        Args:
            user_id: The user's id (ignored).
            facts: The full new fact set.

        Raises:
            TypeError: Never.
        """
        self.facts = list(facts)
        self.fact_replacements += 1

    async def get_digest_facts(self, user_id: uuid.UUID) -> list[DigestFact]:
        """Return the stored facts.

        Args:
            user_id: The user's id (ignored).

        Returns:
            The stored facts.

        Raises:
            TypeError: Never.
        """
        return list(self.facts)

    async def replace_traits(self, user_id: uuid.UUID, traits: list[Trait]) -> None:
        """Replace the stored trait set wholesale.

        Args:
            user_id: The user's id (ignored).
            traits: The full new trait set.

        Raises:
            TypeError: Never.
        """
        self.traits = list(traits)

    async def get_traits(self, user_id: uuid.UUID) -> list[Trait]:
        """Return the stored traits.

        Args:
            user_id: The user's id (ignored).

        Returns:
            The stored traits.

        Raises:
            TypeError: Never.
        """
        return list(self.traits)

    async def add_narrative(self, narrative: Narrative) -> None:
        """Append a narrative version.

        Args:
            narrative: The narrative to store.

        Raises:
            TypeError: Never.
        """
        self.narratives.append(narrative)

    async def get_latest_narrative(self, user_id: uuid.UUID) -> Narrative | None:
        """Return the highest-version narrative.

        Args:
            user_id: The user's id (ignored).

        Returns:
            The latest narrative, or ``None``.

        Raises:
            TypeError: Never.
        """
        if not self.narratives:
            return None
        return max(self.narratives, key=lambda narrative: narrative.version)

    async def get_mirror_actions(self, user_id: uuid.UUID) -> list:
        """Return an empty Mirror edit log (N13 is exercised in verify_mirror).

        Args:
            user_id: The user's id (ignored).

        Returns:
            No actions.

        Raises:
            TypeError: Never.
        """
        return []


def _tape() -> tuple[list[Trace], list[Signal]]:
    """Build the synthetic two-session tape.

    Returns:
        ``(traces, signals)`` — 4 turns per session, session B carrying the
        chunk marker, plus one barge-in signal.

    Raises:
        pydantic.ValidationError: If a fixture field is malformed.
    """
    session_a, session_b = uuid.uuid4(), uuid.uuid4()
    lines_a = [
        "i'll hit the gym three times this week, holding myself to it",
        "so i skipped the gym again yesterday",
        "just give me the blunt version on this work thing",
        "you were right to push me on sleep",
    ]
    lines_b = [
        f"let's talk about the {_SESSION_B_MARKER} for the trip",
        "give it to me straight, which itinerary is smarter",
        "okay ease up, money stuff stresses me out",
        "let's change the subject from spending",
    ]
    traces = [
        Trace(
            user_id=_USER_ID,
            session_id=session_a,
            turn_index=index,
            transcript=text,
            chosen_arm="comply",
            response="mm-hm.",
            created_at=_NOW - timedelta(minutes=40 - index),
        )
        for index, text in enumerate(lines_a)
    ] + [
        Trace(
            user_id=_USER_ID,
            session_id=session_b,
            turn_index=index,
            transcript=text,
            chosen_arm="push_back",
            response="noted.",
            created_at=_NOW - timedelta(minutes=20 - index),
        )
        for index, text in enumerate(lines_b)
    ]
    signals = [Signal(trace_id=traces[7].id, user_id=_USER_ID, detector="barge_in", payload={})]
    return traces, signals


def _content(fact: DigestFact) -> tuple:
    """Project a fact onto its id-free content for determinism comparison.

    Args:
        fact: The fact to project.

    Returns:
        A comparable tuple of everything except generated ids.

    Raises:
        TypeError: Never.
    """
    return (
        fact.text,
        fact.verifiable_by_tape,
        fact.precision,
        fact.commitment_status,
        len(fact.supporting_trace_ids),
        fact.last_attested_at,
    )


def _stated(traits: list[Trait], dimension: str) -> float:
    """Read one trait's stated-channel precision.

    Args:
        traits: The derived traits.
        dimension: Which trait to read.

    Returns:
        Its stated precision.

    Raises:
        StopIteration: If the dimension was not derived.
    """
    return next(trait for trait in traits if trait.dimension == dimension).precision.stated


async def _check_changepoint() -> None:
    """Check 5: recent divergence demotes pre-shift evidence.

    Two identical evidence sets, except the contradictions are recent in one
    and as old as the congruent evidence in the other. Diffuse haircut and
    diversity are equal in both, so the precision ratio isolates demotion.

    Raises:
        VerificationError: If demotion does not widen the prior as configured.
    """
    proposal = TraitReflection(
        traits=[
            ProposedTrait(
                dimension="steadiness",
                base_tendency="Holds positions under pressure",
                congruent_fact_indices=[0, 1, 2],
                contradictions=[
                    TraitContradiction(fact_index=3, direction="folds"),
                    TraitContradiction(fact_index=4, direction="folds"),
                    TraitContradiction(fact_index=5, direction="folds"),
                ],
            )
        ]
    )

    def evidence(contradictions_at: datetime) -> list[FactWithContext]:
        """Build the fixed evidence set with a movable contradiction date.

        Args:
            contradictions_at: When the contradicting facts were attested.

        Returns:
            Six facts: three old congruent, three contradicting.

        Raises:
            pydantic.ValidationError: If a fixture field is malformed.
        """
        old = _NOW - timedelta(days=35)
        items = [
            ("Held firm in an argument about plans", "plans", old),
            ("Held firm about the deadline", "deadlines", old),
            ("Held firm about the diet", "diet", old),
            ("Folded when pressed about plans lately", "recent plans", contradictions_at),
            ("Folded about the deadline lately", "recent deadlines", contradictions_at),
            ("Folded about the diet lately", "recent diet", contradictions_at),
        ]
        return [
            FactWithContext(
                fact=DigestFact(
                    user_id=_USER_ID,
                    text=text,
                    precision=ChannelPrecision(stated=0.5),
                    last_attested_at=attested,
                ),
                context=context,
            )
            for text, context, attested in items
        ]

    shifted = await derive_traits(
        _USER_ID, evidence(_NOW), MockDigestClient(reflection=proposal), _SETTINGS
    )
    stable = await derive_traits(
        _USER_ID,
        evidence(_NOW - timedelta(days=35)),
        MockDigestClient(reflection=proposal),
        _SETTINGS,
    )
    ratio = _stated(shifted, "steadiness") / _stated(stable, "steadiness")
    _check(
        "change-point demotes pre-shift evidence to a widened prior "
        f"(precision ratio {ratio:.2f} == demotion {_SETTINGS.changepoint_demotion})",
        abs(ratio - _SETTINGS.changepoint_demotion) < 1e-9,
    )


async def _check_retrieval(repo: FakeRepository) -> None:
    """Check 6: retrieval formatting, rule 9, broken_commitment, disputed.

    Args:
        repo: The repository already holding one derivation's output.

    Raises:
        VerificationError: If any retrieval condition fails.
    """
    # A narrative must exist for the rule-9 field split to mean anything.
    store = MemoryStore(repo, _USER_ID, settings=_SETTINGS)
    await store.load()

    # The stub embedder only matches identical text, so the relevant turn
    # quotes the commitment fact verbatim; a real model matches semantically.
    relevant = await store.for_turn(_GYM_COMMITMENT)
    _check("a relevant broken commitment reaches the gate", relevant.broken_commitment)
    _check(
        "retrieval passes precision alongside content",
        any("stated 0.75" in line for line in relevant.facts),
    )
    _check(
        "retrieval marks tape-verifiable facts",
        any("tape-verifiable" in line for line in relevant.facts),
    )
    _check(
        "clustered exception is spelled out on the retrieved trait",
        any("except money: wants a softer tone" in line for line in relevant.traits),
    )
    _check("narrative rides its own field", relevant.narrative == _NARRATIVE_TEXT)
    _check(
        "narrative absent from every reader-facing field (standing rule 9)",
        all(_NARRATIVE_TEXT not in line for line in relevant.facts + relevant.traits),
    )

    unrelated = await store.for_turn("completely unrelated words about the weather")
    _check(
        "an irrelevant broken commitment does not trip the gate",
        not unrelated.broken_commitment,
    )

    disputed_text = repo.facts[1].text
    repo.facts[1] = repo.facts[1].model_copy(update={"disputed": True})
    contested = MemoryStore(repo, _USER_ID, settings=_SETTINGS)
    await contested.load()
    after = await contested.for_turn(_GYM_COMMITMENT)
    _check(
        "a contested fact stops informing the readers",
        all(disputed_text not in line for line in after.facts),
    )
    repo.facts[1] = repo.facts[1].model_copy(update={"disputed": False})


async def main() -> None:
    """Run all N12 acceptance checks against the mocked client.

    Raises:
        VerificationError: If any acceptance condition fails.
    """
    traces, signals = _tape()
    repo = FakeRepository(traces, signals)
    client = MockDigestClient()

    # 1-2. Derivation, replacement semantics, determinism, merge accounting.
    first = await run_digest(_USER_ID, repo, client=client, settings=_SETTINGS)
    facts_after_first = list(repo.facts)
    second = await run_digest(_USER_ID, repo, client=client, settings=_SETTINGS)

    _check("both sessions' turns were read", first.trace_count == 8)
    _check("facts derived from the tape", first.fact_count == 11)
    _check(
        "re-derivation replaces the fact set, never appends",
        repo.fact_replacements == 2 and len(repo.facts) == 11,
    )
    _check(
        "facts re-derive deterministically from the tape",
        [_content(fact) for fact in facts_after_first] == [_content(fact) for fact in repo.facts],
    )
    merged = next(fact for fact in repo.facts if fact.text == _GYM_COMMITMENT)
    _check(
        "re-attested claim merges: three stated attestations -> precision 3/4",
        merged.precision.stated == 0.75 and len(merged.supporting_trace_ids) == 3,
    )
    _check(
        "provenance channels never merge (behavioral untouched by stated evidence)",
        merged.precision.behavioral == 0.0 and merged.precision.user_confirmed == 0.0,
    )
    _check(
        "commitment status attested from the tape",
        merged.commitment_status == CommitmentStatus.BROKEN,
    )

    # 3-4. Contradiction step and context-diversity weighting.
    traits = repo.traits
    direct = next(t for t in traits if t.dimension == "directness_preference")
    _check(
        "clustered contradictions become one visible if-then exception",
        len(direct.exceptions) == 1
        and direct.exceptions[0].context == "money"
        and len(direct.exceptions[0].supporting_fact_ids) == 2,
    )
    _check(
        "an exception costs no precision (it conditions, not weakens)",
        _stated(traits, "directness_preference") == 0.5 * 0.75,
    )
    expected_haircut = _SETTINGS.haircut_per_diffuse**2
    _check(
        "diffuse contradictions take a precision haircut instead of an exception",
        not next(t for t in traits if t.dimension == "directness_preference_diffuse").exceptions
        and abs(_stated(traits, "directness_preference_diffuse") - 0.5 * 0.75 * expected_haircut)
        < 1e-9,
    )
    _check(
        "narrow-context trait shows lower precision than a diverse-context trait "
        "with equal fact count",
        _stated(traits, "gym_preoccupation") < _stated(traits, "directness_preference"),
    )
    _check(
        "evidence scope covers the congruent contexts",
        sorted(direct.evidence_scope) == ["sleep habits", "trip planning", "work decisions"]
        and next(t for t in traits if t.dimension == "gym_preoccupation").evidence_scope
        == ["gym routine"],
    )

    # Narrative: versioned, cited, re-derived.
    _check(
        "narrative versions advance across runs",
        first.narrative_version == 1 and second.narrative_version == 2,
    )
    latest = await repo.get_latest_narrative(_USER_ID)
    _check(
        "narrative cites the traits and facts it draws on",
        latest is not None
        and latest.cited_trait_ids == [direct.id]
        and len(latest.cited_fact_ids) == 2,
    )

    # 5. Change-point demotion.
    await _check_changepoint()

    # 6. Retrieval for the live loop.
    await _check_retrieval(repo)

    logger.info("all N12 digest checks passed")


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("verification failed")
        sys.exit(1)
