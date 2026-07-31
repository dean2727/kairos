"""The N12 derivation pipeline: tape -> facts -> traits -> narrative.

Runs nightly (or on demand via ``scripts/run_digest.py``). Every layer is
re-derived from the one below, from scratch — the stored digests are replaced
wholesale, never edited in place (standing rule 4).
"""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

from kairos.memory.facts import derive_facts
from kairos.memory.llm import DigestLLMClient, default_digest_client
from kairos.memory.mirror import replay_mirror_actions
from kairos.memory.narrative import derive_narrative
from kairos.memory.settings import MemorySettings, memory_settings
from kairos.memory.traits import derive_traits
from kairos.models import MirrorRefresh, RefreshStatus
from kairos.repository import Repository

logger = logging.getLogger(__name__)


class DigestResult(BaseModel):
    """What one user's derivation produced, for logs and the CLI."""

    model_config = ConfigDict(frozen=True)

    user_id: uuid.UUID
    trace_count: int
    fact_count: int
    trait_count: int
    narrative_version: int | None
    stage_latency_ms: dict[str, float]


@contextmanager
def _stage(latencies: dict[str, float], name: str) -> Iterator[None]:
    """Time one stage of the derivation into ``latencies``.

    Args:
        latencies: Accumulator written on exit, in milliseconds.
        name: Stage name.

    Yields:
        None, for the duration of the stage.

    Raises:
        Exception: Whatever the wrapped stage raises; the timing is still
            recorded before it propagates.
    """
    started = time.perf_counter()
    try:
        yield
    finally:
        latencies[name] = (time.perf_counter() - started) * 1000.0


async def run_digest(
    user_id: uuid.UUID,
    repo: Repository,
    *,
    client: DigestLLMClient | None = None,
    settings: MemorySettings | None = None,
) -> DigestResult:
    """Re-derive one user's facts, traits, and narrative from the tape.

    An empty tape yields empty memory: everything re-derives from the
    verbatim tape, so nothing the tape cannot support survives a run.

    Args:
        user_id: The user to derive for.
        repo: Repository holding the tape and the memory tables.
        client: Digest LLM client override (inject a mock in tests).
        settings: Memory settings; loaded from env when omitted.

    Returns:
        Counts and per-stage latencies for the run.

    Raises:
        kairos.memory.errors.DigestCallError: If an LLM call fails.
        kairos.memory.errors.DigestParseError: If a reply fails validation.
        kairos.memory.errors.DigestPromptNotFoundError: If a prompt file is
            missing.
        kairos.repository.RepositoryError: On any read or write failure.
        kairos.config.ConfigError: If required settings are missing.
    """
    cfg = settings or memory_settings()
    llm = client if client is not None else default_digest_client()
    latencies: dict[str, float] = {}
    started = time.perf_counter()

    with _stage(latencies, "tape"):
        traces = await repo.get_traces(user_id, limit=cfg.max_traces)
        traces.sort(key=lambda trace: (trace.created_at, trace.turn_index))
        signals = await repo.get_user_signals(user_id)

    with _stage(latencies, "facts"):
        facts = await derive_facts(user_id, traces, signals, llm, cfg)

    with _stage(latencies, "traits"):
        # Names only — prior trait *content* is discarded; tonight re-derives
        # from facts. Passing the vocabulary stops axis drift across nights.
        prior_traits = await repo.get_traits(user_id)
        established = sorted({trait.dimension for trait in prior_traits})
        traits = await derive_traits(user_id, facts, llm, cfg, established_dimensions=established)

    # The user's Mirror edits re-apply onto the fresh derivation before it is
    # persisted, so confirm/contest/annotate survive the wholesale replace.
    with _stage(latencies, "mirror"):
        actions = await repo.get_mirror_actions(user_id)
        replayed_facts, traits, _ = replay_mirror_actions(
            actions, [item.fact for item in facts], traits, cfg
        )
        await repo.replace_digest_facts(user_id, replayed_facts)
        await repo.replace_traits(user_id, traits)

    with _stage(latencies, "narrative"):
        latest = await repo.get_latest_narrative(user_id)
        narrative = await derive_narrative(
            user_id, facts, traits, latest.version if latest else 0, llm
        )
        if narrative is not None:
            await repo.add_narrative(narrative)
    latencies["total"] = (time.perf_counter() - started) * 1000.0

    result = DigestResult(
        user_id=user_id,
        trace_count=len(traces),
        fact_count=len(facts),
        trait_count=len(traits),
        narrative_version=None if narrative is None else narrative.version,
        stage_latency_ms=latencies,
    )
    logger.info(
        "digest user=%s traces=%d facts=%d traits=%d narrative_v=%s stages=%s",
        user_id,
        result.trace_count,
        result.fact_count,
        result.trait_count,
        result.narrative_version,
        {name: round(value, 1) for name, value in latencies.items()},
    )
    return result


async def run_tracked_digest(
    user_id: uuid.UUID,
    repo: Repository,
    *,
    client: DigestLLMClient | None = None,
    settings: MemorySettings | None = None,
) -> DigestResult:
    """Run one user's digest with a ``mirror_refreshes`` record around it.

    Every real run — nightly or user-triggered — goes through here, so the
    Mirror's refresh button always knows when memory last caught up with the
    tape. ``run_digest`` itself stays record-free for evals and verification.

    Args:
        user_id: The user to derive for.
        repo: Repository holding the tape, the memory tables, and the record.
        client: Digest LLM client override (inject a mock in tests).
        settings: Memory settings; loaded from env when omitted.

    Returns:
        Counts and per-stage latencies for the run.

    Raises:
        kairos.memory.errors.MemoryLayerError: If any derivation stage fails;
            the record is marked failed first.
        kairos.repository.RepositoryError: On any read or write failure.
        kairos.config.ConfigError: If required settings are missing.
    """
    refresh = MirrorRefresh(user_id=user_id)
    await repo.add_mirror_refresh(refresh)
    try:
        result = await run_digest(user_id, repo, client=client, settings=settings)
    except Exception:
        failed = refresh.model_copy(
            update={"status": RefreshStatus.FAILED, "finished_at": datetime.now(UTC)}
        )
        # Best effort: the derivation error is what should propagate.
        try:
            await repo.update_mirror_refresh(failed)
        except Exception:
            logger.exception("could not mark refresh %s failed", refresh.id)
        raise
    succeeded = refresh.model_copy(
        update={"status": RefreshStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    await repo.update_mirror_refresh(succeeded)
    return result
