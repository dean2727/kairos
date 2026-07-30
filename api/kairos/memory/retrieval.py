"""Per-session memory retrieval for the live decision path.

Digests only change overnight, so a session loads them once and ranks
in-process per turn (one transcript embedding, no per-turn database reads on
the speech path). Retrieval passes precision alongside content, and the
narrative rides in its own field so it can reach the system prompt without
ever reaching the readers (standing rule 9).
"""

import logging
import uuid

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kairos.decision.readers_local import embed_texts
from kairos.memory.settings import MemorySettings, memory_settings
from kairos.models import CommitmentStatus, DigestFact, Narrative, Trait
from kairos.repository import Repository, RepositoryError

logger = logging.getLogger(__name__)

_CHANNELS = ("behavioral", "stated", "user_confirmed")


class TurnMemory(BaseModel):
    """What one turn retrieves from memory, already split by consumer.

    ``facts`` and ``traits`` may condition perception (readers) and
    expression; ``narrative`` conditions expression only.
    """

    model_config = ConfigDict(frozen=True)

    facts: list[str] = Field(default_factory=list)
    traits: list[str] = Field(default_factory=list)
    narrative: str | None = None
    broken_commitment: bool = False
    has_facts: bool = False


def _format_fact(fact: DigestFact) -> str:
    """Render one fact with its provenance and precision for a prompt.

    Args:
        fact: The fact to render.

    Returns:
        The fact text with per-channel precision and tape-verifiability.

    Raises:
        TypeError: If ``fact`` is not a ``DigestFact``.
    """
    channels = ", ".join(
        f"{name.replace('_', '-')} {getattr(fact.precision, name):.2f}"
        for name in _CHANNELS
        if getattr(fact.precision, name) > 0.0
    )
    qualifiers = [
        part for part in (channels, "tape-verifiable" if fact.verifiable_by_tape else "") if part
    ]
    return f"{fact.text} ({'; '.join(qualifiers)})" if qualifiers else fact.text


def _format_trait(trait: Trait) -> str:
    """Render one trait with its if-then exceptions for a prompt.

    Args:
        trait: The trait to render.

    Returns:
        The base tendency with its carve-outs spelled out.

    Raises:
        TypeError: If ``trait`` is not a ``Trait``.
    """
    rendered = trait.base_tendency
    if trait.exceptions:
        carve_outs = "; ".join(f"except {exc.context}: {exc.direction}" for exc in trait.exceptions)
        rendered = f"{rendered} — {carve_outs}"
    return rendered


def _strength(precision_holder: DigestFact | Trait) -> float:
    """Best single-channel precision, used as a retrieval weight.

    Channels are compared, never summed — a max keeps them unmerged
    (standing rule 6).

    Args:
        precision_holder: The fact or trait whose precision to read.

    Returns:
        The strongest channel's precision.

    Raises:
        AttributeError: If the object has no ``precision``.
    """
    return max(getattr(precision_holder.precision, name) for name in _CHANNELS)


class MemoryStore:
    """One session's loaded memory, ranked per turn on the speech path."""

    def __init__(
        self, repo: Repository, user_id: uuid.UUID, settings: MemorySettings | None = None
    ) -> None:
        """Create an empty store; call :meth:`load` before the first turn.

        Args:
            repo: Repository holding the memory tables.
            user_id: Whose memory to load.
            settings: Memory settings; loaded from env when omitted.

        Raises:
            kairos.config.ConfigError: If settings must be loaded and fail
                validation.
        """
        self._repo = repo
        self._user_id = user_id
        self._settings = settings or memory_settings()
        self._facts: list[DigestFact] = []
        self._traits: list[Trait] = []
        self._narrative: Narrative | None = None
        self._fact_matrix: np.ndarray | None = None
        self._loaded = False

    @property
    def loaded(self) -> bool:
        """Whether :meth:`load` has completed (successfully or degraded).

        Returns:
            True after the first ``load`` call finishes.

        Raises:
            AttributeError: Never.
        """
        return self._loaded

    async def load(self) -> None:
        """Read this user's digests once for the session.

        A repository failure degrades to empty memory rather than failing the
        session: a turn without memory is a worse read, not a dead voice loop.

        Raises:
            RepositoryError: Never propagated; logged and degraded to empty.
        """
        try:
            self._facts = [
                fact
                for fact in await self._repo.get_digest_facts(self._user_id)
                # A contested fact stops informing the readers at full
                # weight; until the Mirror can re-weigh it, it sits out.
                if not fact.disputed
            ]
            self._traits = await self._repo.get_traits(self._user_id)
            self._narrative = await self._repo.get_latest_narrative(self._user_id)
        except RepositoryError:
            logger.exception("memory load failed; session runs memory-free")
            self._facts, self._traits, self._narrative = [], [], None
        rows = [fact.embedding for fact in self._facts if fact.embedding is not None]
        keep = [fact for fact in self._facts if fact.embedding is not None]
        dropped = len(self._facts) - len(keep)
        if dropped:
            logger.warning("%d facts had no embedding and cannot be retrieved", dropped)
        self._facts = keep
        self._fact_matrix = np.asarray(rows) if rows else None
        self._loaded = True
        logger.info(
            "memory loaded: %d facts, %d traits, narrative=%s (user=%s)",
            len(self._facts),
            len(self._traits),
            "yes" if self._narrative else "no",
            self._user_id,
        )

    async def for_turn(self, transcript: str) -> TurnMemory:
        """Rank this session's memory for one turn.

        Facts are ranked by transcript similarity weighted by their strongest
        channel precision; traits by precision (they are few and broadly
        applicable). ``broken_commitment`` is attested only when a broken
        commitment fact is relevant to this turn's topic — the constitution
        scopes the flatter-shaped-comply gate to the matter at hand.

        Args:
            transcript: The turn's (possibly interim) transcript.

        Returns:
            The turn's :class:`TurnMemory`.

        Raises:
            OSError: If the embedding model cannot load.
            ValueError: If the transcript cannot be encoded.
        """
        if not self._facts and not self._traits and self._narrative is None:
            return TurnMemory()

        fact_lines: list[str] = []
        broken = False
        if self._fact_matrix is not None:
            query = (await embed_texts([transcript]))[0]
            similarities = self._fact_matrix @ query
            scores = [
                float(similarity) * (0.25 + 0.75 * _strength(fact))
                for fact, similarity in zip(self._facts, similarities, strict=True)
            ]
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            top = order[: self._settings.top_k_facts]
            fact_lines = [_format_fact(self._facts[i]) for i in top]
            broken = any(
                fact.commitment_status == CommitmentStatus.BROKEN
                and float(similarity) >= self._settings.commitment_relevance_threshold
                for fact, similarity in zip(self._facts, similarities, strict=True)
            )

        ranked_traits = sorted(self._traits, key=_strength, reverse=True)
        trait_lines = [
            _format_trait(trait) for trait in ranked_traits[: self._settings.top_k_traits]
        ]

        return TurnMemory(
            facts=fact_lines,
            traits=trait_lines,
            narrative=None if self._narrative is None else self._narrative.text,
            broken_commitment=broken,
            has_facts=bool(self._facts),
        )
