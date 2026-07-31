"""Layer-2 derivation: conditioned traits from facts, with a contradiction step.

The LLM proposes tendencies and reports every contradicting fact; everything
after that is deterministic numerics. Clustered contradictions become visible
if-then exceptions; diffuse ones take a precision haircut — incongruence
always does something visible, never averages away. Precision weights context
diversity (distinct context clusters, not raw fact count), and a change-point
demotes pre-shift evidence to a widened prior instead of deleting it.
"""

import logging
import uuid
from datetime import timedelta

import numpy as np
from pydantic import BaseModel, ConfigDict

from kairos.decision.readers_local import embed_texts
from kairos.memory.clustering import leader_clusters
from kairos.memory.facts import FactWithContext
from kairos.memory.llm import DigestLLMClient, render_memory_prompt
from kairos.memory.settings import MemorySettings, memory_settings
from kairos.models import ChannelPrecision, Trait, TraitException

logger = logging.getLogger(__name__)

_CHANNELS = ("behavioral", "stated", "user_confirmed")


class TraitContradiction(BaseModel):
    """Structured output: one fact that cuts against a proposed tendency."""

    model_config = ConfigDict(extra="forbid")

    fact_index: int
    direction: str


class ProposedTrait(BaseModel):
    """Structured output: one candidate tendency with its evidence split."""

    model_config = ConfigDict(extra="forbid")

    dimension: str
    base_tendency: str
    congruent_fact_indices: list[int]
    contradictions: list[TraitContradiction]


class TraitReflection(BaseModel):
    """Structured output: the reflection pass over the full fact list."""

    model_config = ConfigDict(extra="forbid")

    traits: list[ProposedTrait]


def _render_facts(facts: list[FactWithContext]) -> str:
    """Render the numbered fact list for the reflection prompt.

    Args:
        facts: The derived facts with their contexts.

    Returns:
        One line per fact: number, text, context, evidence channels.

    Raises:
        TypeError: If ``facts`` holds non-``FactWithContext`` items.
    """
    lines = []
    for index, item in enumerate(facts):
        channels = ", ".join(
            f"{name} {getattr(item.fact.precision, name):.2f}"
            for name in _CHANNELS
            if getattr(item.fact.precision, name) > 0.0
        )
        lines.append(f"[{index}] {item.fact.text} (context: {item.context}; {channels})")
    return "\n".join(lines)


def _valid_indices(indices: list[int], count: int, dimension: str) -> list[int]:
    """Drop out-of-range fact indices, keeping order and uniqueness.

    Args:
        indices: Fact numbers the LLM cited.
        count: Number of facts that exist.
        dimension: Trait name, for the log line.

    Returns:
        The usable indices.

    Raises:
        TypeError: If ``indices`` holds non-ints.
    """
    seen: set[int] = set()
    valid: list[int] = []
    for index in indices:
        if 0 <= index < count and index not in seen:
            seen.add(index)
            valid.append(index)
    if len(valid) < len(indices):
        # Dropping exactly ``count`` is the fingerprint of a 1-based reply.
        if count in indices:
            logger.warning(
                "trait %r dropped index %d (= fact count); likely 1-based citation drift",
                dimension,
                count,
            )
        logger.warning("trait %r cited invalid fact indices; dropped them", dimension)
    return valid


def _render_established(dimensions: list[str]) -> str:
    """Render prior-night dimension names for the reflection prompt.

    Args:
        dimensions: Distinct snake_case axis names from the last derivation.

    Returns:
        A bullet list, or ``"(none)"`` when the user has no prior traits.

    Raises:
        TypeError: If ``dimensions`` holds non-strings.
    """
    if not dimensions:
        return "(none)"
    return "\n".join(f"- {name}" for name in dimensions)


def _changepoint_weights(
    congruent: list[FactWithContext],
    contradicting: list[FactWithContext],
    cfg: MemorySettings,
    dimension: str,
) -> dict[uuid.UUID, float]:
    """Weight congruent evidence, demoting pre-shift facts on a change-point.

    A change-point is declared when enough recent evidence exists and most of
    it contradicts the base tendency — the full-history posterior and the
    recent window disagree. Pre-shift congruent evidence then keeps only the
    demotion weight (a widened prior), it is never deleted.

    Args:
        congruent: Facts supporting the base tendency.
        contradicting: Facts cutting against it.
        cfg: Memory settings (window, minimum, divergence, demotion).
        dimension: Trait name, for the log line.

    Returns:
        Weight per congruent fact id (1.0, or the demotion weight pre-shift).

    Raises:
        ValueError: If ``congruent`` is empty.
    """
    newest = max(item.fact.last_attested_at for item in congruent + contradicting)
    cutoff = newest - timedelta(days=cfg.changepoint_recent_days)
    recent_congruent = sum(1 for item in congruent if item.fact.last_attested_at >= cutoff)
    recent_contradicting = sum(1 for item in contradicting if item.fact.last_attested_at >= cutoff)
    recent_total = recent_congruent + recent_contradicting
    shifted = (
        recent_total >= cfg.changepoint_min_recent
        and recent_contradicting / recent_total >= cfg.changepoint_divergence
    )
    if shifted:
        logger.info(
            "change-point on trait %r: %d/%d recent evidence diverges; "
            "pre-shift evidence demoted to weight %.2f",
            dimension,
            recent_contradicting,
            recent_total,
            cfg.changepoint_demotion,
        )
    return {
        item.fact.id: (
            cfg.changepoint_demotion if shifted and item.fact.last_attested_at < cutoff else 1.0
        )
        for item in congruent
    }


def _trait_precision(
    congruent: list[FactWithContext],
    weights: dict[uuid.UUID, float],
    diversity: int,
    haircut: float,
) -> ChannelPrecision:
    """Compute per-channel trait precision, weighted by context diversity.

    Per channel: the weighted mean of supporting facts' channel precision,
    scaled by ``d / (d + 1)`` for ``d`` distinct context clusters — ten facts
    from one repeated situation stay close to one datum counted ten times —
    then by the surviving evidence mass (so change-point demotion widens the
    prior even when fact strengths are uniform), then by the
    diffuse-contradiction haircut.

    Args:
        congruent: Facts supporting the base tendency.
        weights: Change-point weight per congruent fact id.
        diversity: Number of distinct context clusters in the evidence.
        haircut: Multiplicative haircut from diffuse contradictions.

    Returns:
        The trait's channel precision (channels never merge).

    Raises:
        ZeroDivisionError: Never; ``congruent`` is non-empty and weights
            are positive.
    """
    total_weight = sum(weights[item.fact.id] for item in congruent)
    mass = total_weight / len(congruent)
    diversity_factor = diversity / (diversity + 1)
    values = {}
    for name in _CHANNELS:
        strength = (
            sum(getattr(item.fact.precision, name) * weights[item.fact.id] for item in congruent)
            / total_weight
        )
        values[name] = strength * diversity_factor * mass * haircut
    return ChannelPrecision(**values)


def _build_trait(
    user_id: uuid.UUID,
    proposal: ProposedTrait,
    facts: list[FactWithContext],
    context_embeddings: np.ndarray,
    cfg: MemorySettings,
) -> Trait | None:
    """Turn one proposed trait into a conditioned, precision-weighted trait.

    Args:
        user_id: The user the trait belongs to.
        proposal: The LLM's proposal for this dimension.
        facts: The full derived fact list (indices refer into it).
        context_embeddings: One row per fact, aligned with ``facts``.
        cfg: Memory settings.

    Returns:
        The conditioned trait, or ``None`` when no valid congruent evidence
        survives index validation.

    Raises:
        ValueError: If embeddings are misaligned with the fact list.
    """
    congruent_idx = _valid_indices(proposal.congruent_fact_indices, len(facts), proposal.dimension)
    if not congruent_idx:
        logger.warning("trait %r has no valid congruent facts; skipped", proposal.dimension)
        return None
    contradictions = [c for c in proposal.contradictions if c.fact_index in range(len(facts))]
    congruent = [facts[i] for i in congruent_idx]
    contradicting = [facts[c.fact_index] for c in contradictions]

    # Context diversity and evidence scope from the congruent evidence.
    congruent_clusters = leader_clusters(
        context_embeddings[congruent_idx], cfg.context_cluster_threshold
    )
    evidence_scope = [facts[congruent_idx[cluster[0]]].context for cluster in congruent_clusters]

    # Contradiction step: clustered -> exception, diffuse -> haircut.
    exceptions: list[TraitException] = []
    diffuse = 0
    if contradictions:
        rows = context_embeddings[[c.fact_index for c in contradictions]]
        for cluster in leader_clusters(rows, cfg.context_cluster_threshold):
            if len(cluster) >= cfg.exception_min_cluster:
                leader = contradictions[cluster[0]]
                exceptions.append(
                    TraitException(
                        context=facts[leader.fact_index].context,
                        direction=leader.direction,
                        supporting_fact_ids=[
                            facts[contradictions[i].fact_index].fact.id for i in cluster
                        ],
                    )
                )
            else:
                diffuse += len(cluster)

    weights = _changepoint_weights(congruent, contradicting, cfg, proposal.dimension)
    precision = _trait_precision(
        congruent,
        weights,
        diversity=len(congruent_clusters),
        haircut=cfg.haircut_per_diffuse**diffuse,
    )
    return Trait(
        user_id=user_id,
        dimension=proposal.dimension,
        base_tendency=proposal.base_tendency,
        exceptions=exceptions,
        evidence_scope=evidence_scope,
        precision=precision,
        supporting_fact_ids=[item.fact.id for item in congruent],
    )


async def derive_traits(
    user_id: uuid.UUID,
    facts: list[FactWithContext],
    client: DigestLLMClient,
    settings: MemorySettings | None = None,
    *,
    established_dimensions: list[str] | None = None,
) -> list[Trait]:
    """Derive the user's conditioned traits from the current fact set.

    Args:
        user_id: The user the traits belong to.
        facts: The freshly derived facts (with contexts).
        client: LLM client for the reflection call.
        settings: Memory settings; loaded from env when omitted.
        established_dimensions: Dimension names from the prior night, for
            reuse-before-coining. Naming vocabulary only — no evidence is
            carried forward. Empty when this is the first derivation.

    Returns:
        The conditioned traits, in proposal order.

    Raises:
        DigestCallError: If the reflection call fails.
        DigestParseError: If the structured reply fails validation.
        DigestPromptNotFoundError: If the reflection prompt is missing.
        DigestPromptRenderError: If the prompt cannot be filled.
        OSError: If the embedding model cannot load.
    """
    cfg = settings or memory_settings()
    if not facts:
        return []

    prompt = render_memory_prompt(
        "trait_reflection",
        facts=_render_facts(facts),
        established_dimensions=_render_established(established_dimensions or []),
    )
    reflection = await client.complete_structured(prompt, TraitReflection, "traits")

    # Re-embed contexts rather than trusting stored vectors' order: the fact
    # list is in memory and small, and alignment bugs here would be silent.
    context_embeddings = await embed_texts([item.context for item in facts])

    traits = [
        trait
        for proposal in reflection.traits
        if (trait := _build_trait(user_id, proposal, facts, context_embeddings, cfg)) is not None
    ]
    logger.info(
        "derived %d traits (%d proposed) from %d facts (user=%s)",
        len(traits),
        len(reflection.traits),
        len(facts),
        user_id,
    )
    return traits
