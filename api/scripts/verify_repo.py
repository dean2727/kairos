"""N2 acceptance check: round-trip every entity through the repository.

Run against a migrated database:

    cd api && uv run python scripts/verify_repo.py

Creates its own rows, asserts equality after read-back (including that
provenance-channel precision survives without merging), then cleans up.
"""

import asyncio
import logging
import sys
import uuid

from sqlalchemy import delete

from kairos.db.engine import build_engine, build_session_factory
from kairos.db.orm import (
    DetectorReliabilityRow,
    DigestFactRow,
    NarrativeRow,
    SignalRow,
    ThetaRow,
    TraceRow,
    TraitRow,
    UserRow,
)
from kairos.logging_conf import setup_logging
from kairos.models import (
    EMBEDDING_DIM,
    ArmPosterior,
    ChannelPrecision,
    CommitmentStatus,
    DetectorReliability,
    DigestFact,
    FeatureValue,
    Narrative,
    Signal,
    Trace,
    Trait,
    TraitException,
    User,
)
from kairos.repository import PostgresRepository

logger = logging.getLogger(__name__)


class VerificationError(Exception):
    """Raised when a round-trip does not return what was stored."""


def _check(label: str, condition: bool) -> None:
    """Assert one acceptance condition.

    Args:
        label: Human-readable name of the check.
        condition: The condition that must hold.

    Raises:
        VerificationError: If the condition is false.
    """
    if not condition:
        raise VerificationError(f"round-trip failed: {label}")
    logger.info("ok: %s", label)


async def main() -> None:
    """Round-trip every entity and clean up.

    Raises:
        VerificationError: If any read-back differs from what was written.
        kairos.repository.RepositoryError: On connection/migration problems
            (e.g. database not migrated, pgvector missing).
    """
    engine = build_engine()
    sessions = build_session_factory(engine)
    repo = PostgresRepository(sessions)

    user = User()
    session_id = uuid.uuid4()

    try:
        await repo.add_user(user)
        fetched_user = await repo.get_user(user.id)
        _check("user", fetched_user is not None and fetched_user.id == user.id)

        posterior = ArmPosterior(
            mean=[0.1, -0.2, 0.3], covariance=[[1.0, 0.0], [0.0, 1.0]], observation_count=4
        )
        await repo.upsert_posterior(user.id, "clarify", posterior)
        posterior.observation_count = 5
        await repo.upsert_posterior(user.id, "clarify", posterior)  # exercise update path
        posteriors = await repo.get_posteriors(user.id)
        _check(
            "theta upsert + read",
            posteriors["clarify"].observation_count == 5
            and posteriors["clarify"].mean == posterior.mean,
        )

        trace = Trace(
            user_id=user.id,
            session_id=session_id,
            turn_index=0,
            transcript="i skipped the gym again lol",
            raw_features={"stakes": FeatureValue(value=0.8, reliability=0.9)},
            calibrated_features={"stakes": FeatureValue(value=0.7, reliability=0.9)},
            gated_arms=["comply", "clarify", "push_back"],
            draws={"comply": 0.4, "clarify": 0.6, "push_back": 0.7},
            chosen_arm="push_back",
            corpus_hash="deadbeef",
            stage_latency_ms={"readers": 180.5, "draw": 0.8},
        )
        await repo.insert_trace(trace)
        await repo.update_trace_response(trace.id, "You committed to three sessions...")
        traces = await repo.get_traces(user.id, session_id=session_id)
        _check(
            "trace insert + response update",
            len(traces) == 1
            and traces[0].chosen_arm == "push_back"
            and traces[0].response is not None
            and traces[0].raw_features["stakes"].reliability == 0.9,
        )

        signal = Signal(
            trace_id=trace.id, user_id=user.id, detector="barge_in", payload={"at_ms": 3200}
        )
        await repo.add_signal(signal)
        signals = await repo.get_signals(trace.id)
        _check("signal", len(signals) == 1 and signals[0].detector == "barge_in")

        user_signals = await repo.get_user_signals(user.id)
        _check(
            "user signals in one query",
            len(user_signals) == 1 and user_signals[0].trace_id == trace.id,
        )

        users = await repo.list_users()
        _check("user appears in list_users", any(u.id == user.id for u in users))

        fact = DigestFact(
            user_id=user.id,
            text="Committed to gym 3x/week; skipped twice this month.",
            embedding=[0.0] * EMBEDDING_DIM,
            context_embedding=[0.1] * EMBEDDING_DIM,
            verifiable_by_tape=True,
            precision=ChannelPrecision(behavioral=0.8, stated=0.5, user_confirmed=0.0),
            commitment_status=CommitmentStatus.BROKEN,
            supporting_trace_ids=[trace.id],
        )
        await repo.replace_digest_facts(user.id, [fact])
        facts = await repo.get_digest_facts(user.id)
        _check(
            "digest fact + unmerged provenance channels",
            len(facts) == 1
            and facts[0].precision.behavioral == 0.8
            and facts[0].precision.stated == 0.5
            and facts[0].precision.user_confirmed == 0.0
            and facts[0].verifiable_by_tape
            and facts[0].commitment_status == CommitmentStatus.BROKEN
            and facts[0].supporting_trace_ids == [trace.id],
        )

        trait = Trait(
            user_id=user.id,
            dimension="directness_preference",
            base_tendency="prefers direct challenge over reassurance",
            exceptions=[
                TraitException(
                    context="money topics",
                    direction="softer",
                    supporting_fact_ids=[fact.id],
                    user_attested=True,
                )
            ],
            evidence_scope=["fitness", "work"],
            precision=ChannelPrecision(behavioral=0.6, stated=0.3, user_confirmed=0.2),
            supporting_fact_ids=[fact.id],
        )
        await repo.replace_traits(user.id, [trait])
        traits = await repo.get_traits(user.id)
        _check(
            "trait with exceptions + scope",
            len(traits) == 1
            and traits[0].exceptions[0].context == "money topics"
            and traits[0].exceptions[0].user_attested
            and traits[0].evidence_scope == ["fitness", "work"]
            and traits[0].precision.behavioral == 0.6,
        )

        narrative = Narrative(
            user_id=user.id,
            text="Trusts direct feedback on fitness; double-check money topics.",
            cited_trait_ids=[trait.id],
            cited_fact_ids=[fact.id],
            version=1,
        )
        await repo.add_narrative(narrative)
        latest = await repo.get_latest_narrative(user.id)
        _check(
            "narrative with citations",
            latest is not None and latest.cited_trait_ids == [trait.id],
        )

        entry = DetectorReliability(detector="barge_in", reliability=0.92)
        await repo.upsert_detector_reliability(entry)
        reliabilities = await repo.get_detector_reliabilities()
        _check("detector reliability", reliabilities["barge_in"].reliability == 0.92)

        logger.info("all N2 round-trips passed")
    finally:
        # Clean up scratch rows (children first; no cascades configured).
        async with sessions.begin() as session:
            await session.execute(delete(SignalRow).where(SignalRow.user_id == user.id))
            await session.execute(delete(NarrativeRow).where(NarrativeRow.user_id == user.id))
            await session.execute(delete(TraitRow).where(TraitRow.user_id == user.id))
            await session.execute(delete(DigestFactRow).where(DigestFactRow.user_id == user.id))
            await session.execute(delete(TraceRow).where(TraceRow.user_id == user.id))
            await session.execute(delete(ThetaRow).where(ThetaRow.user_id == user.id))
            await session.execute(
                delete(DetectorReliabilityRow).where(DetectorReliabilityRow.detector == "barge_in")
            )
            await session.execute(delete(UserRow).where(UserRow.id == user.id))
        await engine.dispose()


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("verification failed")
        sys.exit(1)
