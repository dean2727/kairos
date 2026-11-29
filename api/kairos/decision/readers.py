"""N4 readers: parallel async feature extractors under a hard timeout.

Exports :func:`extract_features`, which fans out the LLM readers with
``asyncio.gather`` under ``bandit_settings().reader_timeout_ms`` and degrades
to zero-reliability priors on any timeout or error. Never calls the gate or
bandit, never writes traces — perception only.
"""

import asyncio
import logging
from collections.abc import Coroutine
from functools import lru_cache

import httpx

from kairos.config import bandit_settings
from kairos.decision.readers_errors import ReaderError
from kairos.decision.readers_llm import (
    STAKES_NUMERIC,
    OpenRouterReaderClient,
    ReaderLLMClient,
    classify_stakes,
    sample_interpretations,
)
from kairos.decision.readers_local import embed_texts, interpretation_scatter, local_features
from kairos.decision.readers_prosody import prosody_features
from kairos.decision.readers_types import (
    BaselineStat,
    FeatureVector,
    ProsodyTimings,
    ReaderInput,
    reader_settings,
)
from kairos.models import FeatureValue

__all__ = [
    "BaselineStat",
    "FeatureVector",
    "ProsodyTimings",
    "ReaderInput",
    "extract_features",
]

logger = logging.getLogger(__name__)

# Prior for a degraded reader: mid-scale value, zero reliability so the
# calibration layer treats it as uninformative rather than as evidence.
_PRIOR = FeatureValue(value=0.5, reliability=0.0)


@lru_cache
def _default_client() -> OpenRouterReaderClient:
    """Build and cache the process-wide OpenRouter reader client.

    Returns:
        A shared client over one connection-pooling ``httpx.AsyncClient``.

    Raises:
        kairos.config.ConfigError: If OpenRouter env vars are missing.
    """
    return OpenRouterReaderClient(httpx.AsyncClient())


def _facts_block(facts: list[str]) -> str:
    """Render retrieved digest facts for a prompt.

    Args:
        facts: Retrieved fact texts.

    Returns:
        A bulleted block, or an empty string when there are no facts.

    Raises:
        TypeError: If ``facts`` contains non-strings.
    """
    if not facts:
        return ""
    return "Known facts about this user:\n" + "\n".join(f"- {fact}" for fact in facts)


def _traits_block(traits: list[str]) -> str:
    """Render retrieved traits for a prompt.

    Args:
        traits: Retrieved trait texts.

    Returns:
        A bulleted block, or an empty string when there are no traits.

    Raises:
        TypeError: If ``traits`` contains non-strings.
    """
    if not traits:
        return ""
    return "Known traits of this user:\n" + "\n".join(f"- {trait}" for trait in traits)


def _context_block(context: list[str]) -> str:
    """Render what is known about the person's workspace for a prompt.

    Args:
        context: Lines describing the workspace right now.

    Returns:
        A bulleted block, or an empty string when there is no context.

    Raises:
        TypeError: If ``context`` contains non-strings.
    """
    if not context:
        return ""
    return "What is going on in this user's workspace right now:\n" + "\n".join(
        f"- {line}" for line in context
    )


def _memory_tiers(turn: ReaderInput) -> list[tuple[str, str]]:
    """Build the (tier name, memory block) pairs for this turn.

    Memory-free always runs; the context-, fact- and trait-conditioned runs
    exist only when their input does — no input, no measurement. Each tier is
    read on top of the ones before it, so the gap between two tiers is the
    confidence the later layer introduced (standing rule 3).

    Args:
        turn: The reader input for this turn.

    Returns:
        Ordered tiers: ``evidence`` first, then ``context``, ``facts`` and
        ``traits`` where present.

    Raises:
        TypeError: If memory fields hold non-strings.
    """
    tiers = [("evidence", "Interpret from the turn alone; you have no memory of this user.")]
    blocks: list[str] = []
    for tier, block in (
        ("context", _context_block(turn.context)),
        ("facts", _facts_block(turn.facts)),
        ("traits", _traits_block(turn.traits)),
    ):
        if block:
            blocks.append(block)
            tiers.append((tier, "\n\n".join(blocks)))
    return tiers


async def _interpretation_features(client: ReaderLLMClient, turn: ReaderInput) -> FeatureVector:
    """Run the tiered interpretation sampler and compute the divergence chain.

    Args:
        client: LLM client to call through.
        turn: The reader input for this turn.

    Returns:
        ``u_<tier>`` scatter features plus ``gap_<tier>`` divergences
        attributing confidence to the memory layer that introduced it.

    Raises:
        ReaderCallError: If an LLM call fails.
        ReaderParseError: If a structured reply fails validation.
        PromptNotFoundError: If the interpretation prompt is missing.
    """
    k = reader_settings().interpretation_samples
    tiers = _memory_tiers(turn)
    samples = await asyncio.gather(
        *(sample_interpretations(client, turn.transcript, block, k, tier) for tier, block in tiers)
    )
    embeddings = await asyncio.gather(*(embed_texts(texts) for texts in samples))
    scatters = [interpretation_scatter(matrix) for matrix in embeddings]
    features: FeatureVector = {}
    previous = None
    for (tier, _), scatter in zip(tiers, scatters, strict=True):
        features[f"u_{tier}"] = FeatureValue(value=scatter)
        if previous is not None:
            # Gap vs the previous tier: the confidence that layer introduced.
            features[f"gap_{tier}"] = FeatureValue(value=scatter - previous)
        previous = scatter
    return features


def _interpretation_priors(turn: ReaderInput) -> FeatureVector:
    """Build the degraded-prior vector matching the tiers this turn would run.

    Args:
        turn: The reader input for this turn.

    Returns:
        Zero-reliability priors for the same feature slots the live run
        would have produced.

    Raises:
        TypeError: If memory fields hold non-strings.
    """
    priors = {"u_evidence": _PRIOR}
    if turn.context:
        priors.update({"u_context": _PRIOR, "gap_context": _PRIOR})
    if turn.facts:
        priors.update({"u_facts": _PRIOR, "gap_facts": _PRIOR})
    if turn.traits:
        priors.update({"u_traits": _PRIOR, "gap_traits": _PRIOR})
    return priors


async def _stakes_features(client: ReaderLLMClient, turn: ReaderInput) -> FeatureVector:
    """Run the digest-conditioned stakes classifier.

    Args:
        client: LLM client to call through.
        turn: The reader input for this turn.

    Returns:
        A single ``stakes`` feature mapped to numeric via ``STAKES_NUMERIC``.

    Raises:
        ReaderCallError: If the LLM call fails.
        ReaderParseError: If the structured reply fails validation.
        PromptNotFoundError: If the stakes prompt is missing.
    """
    label = await classify_stakes(client, turn.transcript, _facts_block(turn.facts))
    return {"stakes": FeatureValue(value=STAKES_NUMERIC[label.stakes])}


async def _guard(
    name: str,
    coro: Coroutine[None, None, FeatureVector],
    fallback: FeatureVector,
    timeout_s: float,
) -> FeatureVector:
    """Run one reader under the hard timeout, degrading to priors on miss.

    Args:
        name: Reader name for logging.
        coro: The reader coroutine.
        fallback: Priors to return when the reader misses or errors.
        timeout_s: Hard budget in seconds.

    Returns:
        The reader's features, or ``fallback`` on timeout/error.

    Raises:
        asyncio.CancelledError: If the surrounding task is cancelled.
    """
    try:
        return await asyncio.wait_for(coro, timeout_s)
    except (TimeoutError, ReaderError, httpx.HTTPError):
        logger.exception("reader %s degraded to priors", name)
        return fallback


async def extract_features(
    turn: ReaderInput, *, client: ReaderLLMClient | None = None
) -> FeatureVector:
    """Extract the full feature vector for one turn.

    Fans the LLM readers out in parallel under the hard reader timeout,
    then merges in the local and prosody features (pure CPU, effectively
    instant). Every value carries a reliability weight; degraded readers
    contribute zero-reliability priors instead of failing the turn.

    Args:
        turn: Transcript, retrieved memory, timings, and user baselines.
        client: Optional LLM client override (inject a mock in tests);
            defaults to the shared OpenRouter client.

    Returns:
        ``dict[str, FeatureValue]`` — the raw (uncalibrated) feature vector.

    Raises:
        kairos.config.ConfigError: If required settings are missing when the
            default client must be constructed.
        asyncio.CancelledError: If the caller cancels the extraction.
    """
    timeout_s = bandit_settings().reader_timeout_ms / 1000.0
    llm = client if client is not None else _default_client()
    interpretation, stakes = await asyncio.gather(
        _guard(
            "interpretation",
            _interpretation_features(llm, turn),
            _interpretation_priors(turn),
            timeout_s,
        ),
        _guard("stakes", _stakes_features(llm, turn), {"stakes": _PRIOR}, timeout_s),
    )
    features = {**interpretation, **stakes}
    features.update(local_features(turn.turn_count, turn.rephrase_rate, turn.baselines))
    features.update(prosody_features(turn.prosody, turn.baselines))
    return features
