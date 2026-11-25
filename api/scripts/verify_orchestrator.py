"""N7 acceptance check: transcript in, decision + prompt out, trace row written.

Run with no network access needed (the OpenRouter client is mocked):

    cd api && uv run python scripts/verify_orchestrator.py

Checks, per the N7 acceptance criteria:
    1. One transcript in -> a ``Decision`` whose arm came from the gated set,
       with a compiled system prompt carrying the winning arm's playbook.
    2. The trace row is written and round-trips through the repository with
       features, calibration versions, draws, arm, and per-stage latencies.
    3. Every stage of the path is timed, and the whole path stays inside the
       reader budget plus a small margin.
    4. Standing rule 9: the narrative reaches the system prompt and provably
       never reaches a reader prompt.
    5. Seeded determinism: same seed and inputs -> same arm and draws.
    6. A degraded stakes reader is treated as high-stakes, not as the
       mid-scale prior (no exploration bought by a missing measurement).
"""

import asyncio
import logging
import sys
import uuid

from pydantic import BaseModel

from kairos.config import bandit_settings
from kairos.decision.calibration import CalibrationRegistry, PlattCalibrator
from kairos.decision.gate import gate_settings
from kairos.decision.orchestrator import (
    DecisionRequest,
    RelationshipState,
    decide,
)
from kairos.decision.readers import BaselineStat, ProsodyTimings, ReaderInput
from kairos.decision.readers_llm import InterpretationSamples, StakesLabel
from kairos.logging_conf import setup_logging
from kairos.models import ArmPosterior, Signal, Trace, User
from kairos.sensei import load_corpus

logger = logging.getLogger(__name__)

# Calibration curves are keyed by (signal, model); the mock reader gets its own
# namespace so no real model slug — and no OpenRouter env — is needed here.
_MOCK_MODEL_SLUG = "mock/reader"

_NARRATIVE = "Trust him on logistics; double-check him on anything he calls fine."

_EXPECTED_STAGES = ("corpus", "readers", "calibrate", "gate", "draw", "compile", "total")


class VerificationError(Exception):
    """Raised when an acceptance condition does not hold."""


class MockReaderClient:
    """Instant canned-response LLM client that records every prompt it sees."""

    def __init__(self, stakes: str = "high") -> None:
        """Start with an empty prompt log.

        Args:
            stakes: Stakes label the mock classifier returns.

        Raises:
            TypeError: Never.
        """
        self.stakes = stakes
        self.prompts: list[str] = []

    async def complete_structured(
        self, prompt: str, response_model: type[BaseModel], call_name: str
    ) -> BaseModel:
        """Return a canned structured reply for the requested schema.

        Args:
            prompt: Rendered prompt; recorded for the rule-9 assertion.
            response_model: Expected reply schema.
            call_name: Reader call name.

        Returns:
            A valid instance of ``response_model``.

        Raises:
            VerificationError: If an unexpected schema is requested.
        """
        self.prompts.append(prompt)
        if response_model is InterpretationSamples:
            return InterpretationSamples(
                interpretations=[
                    "He wants permission to skip tomorrow as well.",
                    "He is asking whether the streak still matters.",
                    "He is venting and wants the pattern named.",
                ]
            )
        if response_model is StakesLabel:
            return StakesLabel(stakes=self.stakes)
        raise VerificationError(f"unexpected response model: {response_model}")


class HangingReaderClient:
    """LLM client that never answers — degrades every reader to priors."""

    async def complete_structured(
        self, prompt: str, response_model: type[BaseModel], call_name: str
    ) -> BaseModel:
        """Sleep far past the reader budget.

        Args:
            prompt: Rendered prompt (ignored).
            response_model: Expected reply schema (ignored).
            call_name: Reader call name (ignored).

        Returns:
            Never returns within budget.

        Raises:
            asyncio.CancelledError: When the timeout cancels the call.
        """
        await asyncio.sleep(30.0)
        raise VerificationError("hanging client was awaited to completion")


class FakeRepository:
    """In-memory stand-in for the slice of ``Repository`` the path uses."""

    def __init__(self) -> None:
        """Initialize empty in-memory stores.

        Raises:
            MemoryError: Effectively never.
        """
        self._users: dict[uuid.UUID, User] = {}
        self._posteriors: dict[uuid.UUID, dict[str, ArmPosterior]] = {}
        self._traces: dict[uuid.UUID, Trace] = {}
        self._signals: dict[uuid.UUID, list[Signal]] = {}

    async def add_user(self, user: User) -> None:
        """Store a user in memory.

        Args:
            user: The user to store.

        Raises:
            KeyError: Effectively never (plain dict insert).
        """
        self._users[user.id] = user

    async def get_posteriors(self, user_id: uuid.UUID) -> dict[str, ArmPosterior]:
        """Fetch all stored posteriors for a user.

        Args:
            user_id: The user's id.

        Returns:
            Mapping of arm name to posterior; empty if none stored yet.

        Raises:
            KeyError: Effectively never (``dict.get`` with default).
        """
        return dict(self._posteriors.get(user_id, {}))

    async def upsert_posterior(self, user_id: uuid.UUID, arm: str, posterior: ArmPosterior) -> None:
        """Insert or update one arm's posterior.

        Args:
            user_id: The user's id.
            arm: Arm name.
            posterior: The posterior to store.

        Raises:
            KeyError: Effectively never (setdefault handles missing users).
        """
        self._posteriors.setdefault(user_id, {})[arm] = posterior

    async def insert_trace(self, trace: Trace) -> None:
        """Store a trace row in memory.

        Args:
            trace: The trace to store.

        Raises:
            KeyError: Effectively never (plain dict insert).
        """
        self._traces[trace.id] = trace

    async def get_traces(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID | None = None,
        limit: int = 100,
    ) -> list[Trace]:
        """Fetch stored traces for a user, newest first.

        Args:
            user_id: The user's id.
            session_id: Optional session filter.
            limit: Maximum rows returned.

        Returns:
            Matching traces, newest first.

        Raises:
            KeyError: Effectively never.
        """
        rows = [
            trace
            for trace in self._traces.values()
            if trace.user_id == user_id and (session_id is None or trace.session_id == session_id)
        ]
        rows.sort(key=lambda trace: trace.created_at, reverse=True)
        return rows[:limit]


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


async def _build_repo() -> tuple[object, object | None, User]:
    """Connect to the dev Postgres, falling back to the in-memory fake.

    Returns:
        Tuple of (repository, engine-or-None, scratch user already persisted).
        ``engine`` is ``None`` when the fake is in use.

    Raises:
        VerificationError: Effectively never; connection failures fall back.
    """
    user = User()
    try:
        from kairos.db.engine import build_engine, build_session_factory
        from kairos.repository import PostgresRepository

        engine = build_engine()
        repo = PostgresRepository(build_session_factory(engine))
        await repo.add_user(user)
        logger.info("using dev Postgres for the trace-row check")
        return repo, engine, user
    except Exception:
        logger.exception("dev database unreachable; falling back to in-memory fake")
        fake = FakeRepository()
        await fake.add_user(user)
        logger.info("NOTE: trace-row check ran against the in-memory fake repository")
        return fake, None, user


def _request(user: User, **overrides: object) -> DecisionRequest:
    """Build a fully populated decision request, with per-check overrides.

    Args:
        user: The scratch user this turn belongs to.
        **overrides: Field overrides applied on top of the fixture.

    Returns:
        The constructed ``DecisionRequest``.

    Raises:
        pydantic.ValidationError: If an override has the wrong type.
    """
    fields: dict = {
        "user_id": user.id,
        "session_id": uuid.uuid4(),
        "turn_index": 4,
        "turn": ReaderInput(
            transcript="i skipped the gym again... should i just cancel tomorrow too?",
            facts=["Committed to the gym 3x/week.", "Skipped twice this month."],
            traits=["Prefers a direct challenge over reassurance, except about money."],
            prosody=ProsodyTimings(
                pause_before_ms=900.0,
                speech_rate_wpm=140.0,
                filler_rate=0.12,
                response_latency_ms=1400.0,
                session_latency_median_ms=1100.0,
                session_latency_jitter_ms=220.0,
            ),
            turn_count=7,
            rephrase_rate=0.25,
            baselines={
                "pause": BaselineStat(mean=600.0, std=200.0),
                "response_latency": BaselineStat(mean=50.0, std=120.0),
                "rephrase_rate": BaselineStat(mean=0.1, std=0.05),
            },
        ),
        "narrative": _NARRATIVE,
        "relationship": RelationshipState(broken_commitment=True),
    }
    fields.update(overrides)
    return DecisionRequest(**fields)


async def main() -> None:
    """Run all N7 acceptance checks against a mocked reader client.

    Raises:
        VerificationError: If any acceptance condition fails.
        kairos.sensei.SenseiError: If the corpus cannot load.
    """
    sensei = load_corpus()
    budget_ms = bandit_settings().reader_timeout_ms
    repo, engine, user = await _build_repo()

    try:
        # 1-4. One full turn: decision, prompt, trace row, latencies, rule 9.
        client = MockReaderClient()
        request = _request(user)
        decision = await decide(
            request,
            repo,
            loaded_corpus=sensei,
            registry=CalibrationRegistry(),
            client=client,
            model_slug=_MOCK_MODEL_SLUG,
            seed=42,
        )

        _check("chosen arm came from the gated set", decision.chosen_arm in decision.gated_arms)
        _check(
            "draws cover exactly the feasible arms", set(decision.draws) == set(decision.gated_arms)
        )
        _check("corpus hash stamped on the decision", decision.corpus_hash == sensei.content_hash)
        _check(
            "winning playbook compiled into the system prompt",
            sensei.playbooks[decision.chosen_arm].strip() in decision.system_prompt,
        )
        _check(
            "digest facts and traits compiled into the system prompt",
            all(
                item in decision.system_prompt for item in request.turn.facts + request.turn.traits
            ),
        )
        _check("narrative conditions expression", _NARRATIVE in decision.system_prompt)
        _check(
            "narrative provably absent from every reader prompt (standing rule 9)",
            not any(_NARRATIVE in prompt for prompt in client.prompts),
        )
        _check(
            "every stage timed",
            all(stage in decision.stage_latency_ms for stage in _EXPECTED_STAGES),
        )
        logger.info(
            "stage latencies (ms): %s",
            {name: round(value, 1) for name, value in decision.stage_latency_ms.items()},
        )
        _check(
            "decision path stays inside the reader budget plus margin",
            decision.stage_latency_ms["total"] < budget_ms * 2,
        )
        _check(
            "calibration versions recorded per calibrated signal",
            set(decision.calibration_versions) == set(decision.calibrated_features),
        )

        traces = await repo.get_traces(user.id, session_id=request.session_id)
        stored = next((trace for trace in traces if trace.id == decision.trace_id), None)
        _check("trace row written and readable back", stored is not None)
        _check(
            "trace row carries the full decision",
            stored is not None
            and stored.chosen_arm == decision.chosen_arm
            and stored.gated_arms == decision.gated_arms
            and stored.draws == decision.draws
            and stored.raw_features == decision.raw_features
            and stored.calibrated_features == decision.calibrated_features
            and stored.calibration_versions == decision.calibration_versions
            and stored.corpus_hash == sensei.content_hash
            and set(stored.stage_latency_ms) == set(decision.stage_latency_ms),
        )
        _check(
            "raw and calibrated features both persisted, uncollapsed",
            stored is not None and bool(stored.raw_features) and bool(stored.calibrated_features),
        )

        # 5. Seeded determinism through the whole path.
        again = await decide(
            _request(user, session_id=request.session_id),
            repo,
            loaded_corpus=sensei,
            registry=CalibrationRegistry(),
            client=MockReaderClient(),
            model_slug=_MOCK_MODEL_SLUG,
            seed=42,
        )
        _check(
            "same seed and inputs -> same arm and draws",
            again.chosen_arm == decision.chosen_arm and again.draws == decision.draws,
        )

        # A hot-swapped curve changes the numbers the bandit draws on, without
        # the orchestrator or its callers changing (N5 wired into N7).
        registry = CalibrationRegistry()
        registry.set("stakes", _MOCK_MODEL_SLUG, PlattCalibrator(a=4.0, b=-2.0))
        swapped = await decide(
            _request(user, session_id=request.session_id),
            repo,
            loaded_corpus=sensei,
            registry=registry,
            client=MockReaderClient(),
            model_slug=_MOCK_MODEL_SLUG,
            seed=42,
        )
        _check(
            "hot-swapped calibrator changes calibrated stakes and its version",
            swapped.calibrated_features["stakes"] != decision.calibrated_features["stakes"]
            and swapped.calibration_versions["stakes"] != decision.calibration_versions["stakes"],
        )

        # 6. Degraded stakes reader -> treated as high-stakes, not as the prior.
        degraded = await decide(
            _request(user, session_id=request.session_id),
            repo,
            loaded_corpus=sensei,
            registry=CalibrationRegistry(),
            client=HangingReaderClient(),
            model_slug=_MOCK_MODEL_SLUG,
            seed=42,
        )
        _check(
            "degraded stakes reading is a zero-reliability prior",
            degraded.calibrated_features["stakes"].reliability == 0.0,
        )
        _check(
            "unmeasured stakes gates comply on a broken commitment",
            "comply" not in degraded.gated_arms,
        )
        logger.info(
            "degraded turn: high-stakes threshold %.2f applied, feasible arms %s",
            gate_settings().high_stakes_threshold,
            degraded.gated_arms,
        )

        logger.info("all N7 orchestrator checks passed")
    finally:
        if engine is not None:
            from sqlalchemy import delete

            from kairos.db.engine import build_session_factory
            from kairos.db.orm import ThetaRow, TraceRow, UserRow

            async with build_session_factory(engine).begin() as session:
                await session.execute(delete(TraceRow).where(TraceRow.user_id == user.id))
                await session.execute(delete(ThetaRow).where(ThetaRow.user_id == user.id))
                await session.execute(delete(UserRow).where(UserRow.id == user.id))
            await engine.dispose()


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("verification failed")
        sys.exit(1)
