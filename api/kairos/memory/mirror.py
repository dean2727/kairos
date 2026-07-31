"""Mirror action semantics (N13): confirm, contest, annotate — and replay.

The Mirror is the negotiated-allocation half of transactive memory. Three
standing rules are enforced here rather than in the UI:

- Confirm logs into the user-confirmed channel; on tape-checkable claims it is
  capped by behavioral precision, and a confirm the tape contradicts becomes a
  surfaced *tension*, never a precision bump (surface, don't average).
- Contest re-widens precision and marks the fact disputed; the tape is never
  touched.
- Annotate is parsed into a structured if-then and joins the trait's exception
  list as a *user-attested hypothesis* the tape then tests.

Because digests are replaced wholesale each night, every action is kept in an
append-only log and replayed onto each fresh derivation, matched by content
(fact embedding / trait dimension) rather than row id.
"""

import logging
from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, ConfigDict

from kairos.memory.errors import MemoryLayerError
from kairos.memory.llm import DigestLLMClient, render_memory_prompt
from kairos.memory.settings import MemorySettings
from kairos.models import (
    ChannelPrecision,
    CommitmentStatus,
    DigestFact,
    MirrorAction,
    MirrorActionKind,
    Trait,
    TraitException,
)

logger = logging.getLogger(__name__)


class MirrorActionError(MemoryLayerError):
    """Raised when a Mirror action cannot be applied."""


class ParsedAnnotation(BaseModel):
    """Structured output: one user annotation as an if-then exception."""

    model_config = ConfigDict(extra="forbid")

    context: str
    direction: str


def _tension_text(fact: DigestFact) -> str:
    """Render the you-say / the-tape-says conflict for one fact.

    Args:
        fact: The confirmed fact the tape contradicts.

    Returns:
        The surfaced tension text.

    Raises:
        TypeError: If ``fact`` is not a ``DigestFact``.
    """
    return (
        f"You confirm: {fact.text} "
        "The tape says: this commitment reads as broken on the record. "
        "Worth sitting with, not averaging away."
    )


def apply_confirm(fact: DigestFact, settings: MemorySettings) -> DigestFact:
    """Apply one confirm to a fact.

    Non-checkable claims (preferences, identity): the user's word is primary,
    so the user-confirmed channel steps up freely. Tape-checkable claims: the
    channel never rises above what behavioral evidence supports, and a
    confirm that conflicts with the tape (a broken commitment) surfaces as a
    tension with precision untouched.

    Args:
        fact: The fact being confirmed.
        settings: Memory settings (confirm step size).

    Returns:
        The updated fact (a copy; the input is not mutated).

    Raises:
        MirrorActionError: Never currently; reserved for invalid states.
    """
    if fact.verifiable_by_tape and fact.commitment_status == CommitmentStatus.BROKEN:
        return fact.model_copy(update={"tension": _tension_text(fact)})
    stepped = fact.precision.user_confirmed + settings.mirror_confirm_step
    if fact.verifiable_by_tape:
        # Behavioral cap; max() so a confirm never *lowers* the channel.
        confirmed = max(fact.precision.user_confirmed, min(stepped, fact.precision.behavioral))
    else:
        confirmed = min(1.0, stepped)
    precision = ChannelPrecision(
        behavioral=fact.precision.behavioral,
        stated=fact.precision.stated,
        user_confirmed=confirmed,
    )
    return fact.model_copy(
        update={"precision": precision, "disputed": False, "last_attested_at": datetime.now(UTC)}
    )


def apply_contest(fact: DigestFact, settings: MemorySettings) -> DigestFact:
    """Apply one contest to a fact: mark disputed, re-widen precision.

    The verbatim tape is never deleted; a disputed fact simply stops
    informing the readers at full weight until re-derivation re-earns it.

    Args:
        fact: The fact being contested.
        settings: Memory settings (contest widening factor).

    Returns:
        The updated fact (a copy; the input is not mutated).

    Raises:
        MirrorActionError: Never currently; reserved for invalid states.
    """
    widen = settings.mirror_contest_widen
    precision = ChannelPrecision(
        behavioral=fact.precision.behavioral * widen,
        stated=fact.precision.stated * widen,
        user_confirmed=fact.precision.user_confirmed * widen,
    )
    return fact.model_copy(update={"precision": precision, "disputed": True})


async def parse_annotation(
    trait: Trait, annotation: str, client: DigestLLMClient
) -> TraitException:
    """Parse a free-text annotation into a user-attested if-then exception.

    Args:
        trait: The trait the annotation targets (gives the parse its frame).
        annotation: The user's words.
        client: Digest LLM client (deterministic settings).

    Returns:
        The exception, flagged ``user_attested`` so the tape can test it.

    Raises:
        DigestCallError: If the LLM call fails.
        DigestParseError: If the reply fails schema validation.
        DigestPromptNotFoundError: If the prompt file is missing.
    """
    prompt = render_memory_prompt(
        "annotation_parse",
        dimension=trait.dimension,
        base_tendency=trait.base_tendency,
        annotation=annotation,
    )
    parsed = await client.complete_structured(prompt, ParsedAnnotation, "annotation_parse")
    return TraitException(context=parsed.context, direction=parsed.direction, user_attested=True)


def apply_annotation(trait: Trait, exception: TraitException) -> Trait:
    """Inject a user-attested exception into a trait's exception list.

    Args:
        trait: The trait being annotated.
        exception: The parsed if-then hypothesis.

    Returns:
        The updated trait (a copy; the input is not mutated). A duplicate
        (same context and direction, case-insensitive) is not re-added.

    Raises:
        MirrorActionError: Never currently; reserved for invalid states.
    """
    duplicate = any(
        existing.context.casefold() == exception.context.casefold()
        and existing.direction.casefold() == exception.direction.casefold()
        for existing in trait.exceptions
    )
    if duplicate:
        return trait
    return trait.model_copy(update={"exceptions": [*trait.exceptions, exception]})


def _matching_fact_index(
    action: MirrorAction, facts: list[DigestFact], threshold: float
) -> int | None:
    """Find the freshly derived fact an action targets, by content.

    Args:
        action: The confirm/contest to place.
        facts: The fresh derivation's facts.
        threshold: Cosine similarity at/above which the claim is the same
            (the fact-merge threshold; embeddings are unit-normalized).

    Returns:
        The index of the best match, or ``None`` if nothing clears the bar.

    Raises:
        ValueError: If embedding dimensions disagree (schema violation).
    """
    if action.fact_embedding is None:
        return None
    target = np.asarray(action.fact_embedding)
    best_index, best_score = None, threshold
    for index, fact in enumerate(facts):
        if fact.embedding is None:
            continue
        score = float(np.dot(target, np.asarray(fact.embedding)))
        if score >= best_score:
            best_index, best_score = index, score
    return best_index


def replay_mirror_actions(
    actions: list[MirrorAction],
    facts: list[DigestFact],
    traits: list[Trait],
    settings: MemorySettings,
) -> tuple[list[DigestFact], list[Trait], int]:
    """Re-apply the Mirror's edit log onto a fresh derivation.

    Actions that no longer find their target (the tape stopped supporting the
    claim, or a trait dissolved) are skipped and logged — the derivation is
    the authority on what exists; the log is the authority on what the user
    said about it.

    Args:
        actions: The user's edits, oldest first.
        facts: The fresh derivation's facts.
        traits: The fresh derivation's traits.
        settings: Memory settings.

    Returns:
        The adjusted facts, adjusted traits, and how many actions replayed.

    Raises:
        MirrorActionError: Never currently; orphaned actions are skipped.
    """
    facts = list(facts)
    traits = list(traits)
    replayed = 0
    trait_by_dimension = {trait.dimension.casefold(): index for index, trait in enumerate(traits)}
    for action in actions:
        if action.kind is MirrorActionKind.ANNOTATE:
            index = trait_by_dimension.get((action.dimension or "").casefold())
            if index is None:
                logger.info("mirror replay: no trait matches %r; skipped", action.dimension)
                continue
            exception = TraitException(
                context=str(action.payload.get("context", "in general")),
                direction=str(action.payload.get("direction", "")),
                user_attested=True,
            )
            traits[index] = apply_annotation(traits[index], exception)
            replayed += 1
            continue
        index = _matching_fact_index(action, facts, settings.fact_merge_threshold)
        if index is None:
            logger.info("mirror replay: no fact matches %r; skipped", action.fact_text)
            continue
        if action.kind is MirrorActionKind.CONFIRM:
            facts[index] = apply_confirm(facts[index], settings)
        else:
            facts[index] = apply_contest(facts[index], settings)
        replayed += 1
    if actions:
        logger.info("mirror replay: %d of %d actions re-applied", replayed, len(actions))
    return facts, traits, replayed
