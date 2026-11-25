"""Measure how many milliseconds the decision layer adds to a status question.

Every question in a versioned list goes through the same path the voice agent's
``DecisionProcessor._decide`` takes: memory retrieval for the turn, then
``decide(..., persist=False)`` with the default (live OpenRouter) reader client,
the process-wide corpus and calibration registry. Nothing is written to the tape.

    cd api && uv run python scripts/measure_decision_latency.py --user-id <uuid>

Without ``--user-id`` a fresh, unpersisted user id is used, so the turn runs
memory-free (evidence + stakes readers only). Model names, temperature, token
limits, sample count and the reader timeout all come from the existing config.
"""

import argparse
import asyncio
import logging
import statistics
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from kairos.agent.prosody import SessionTimingTracker
from kairos.config import bandit_settings, openrouter_settings
from kairos.db.engine import build_engine, build_session_factory
from kairos.decision.orchestrator import DecisionRequest, RelationshipState, decide
from kairos.decision.readers_types import ReaderInput, reader_settings
from kairos.logging_conf import setup_logging
from kairos.memory import MemoryStore, TurnMemory
from kairos.models import FeatureValue
from kairos.repository import PostgresRepository, Repository

logger = logging.getLogger(__name__)

_DEFAULT_QUESTIONS = Path(__file__).parent / "data" / "status_questions_v1.txt"

# "memory" is the voice path's retrieval before decide(); "end_to_end" is
# memory + decide() wall clock — what the layer adds before the main model.
_STAGES = (
    "memory",
    "corpus",
    "readers",
    "calibrate",
    "gate",
    "draw",
    "compile",
    "total",
    "end_to_end",
)

_READER_LOGGER = "kairos.decision.readers_llm"
_READER_LOG_PREFIX = "reader call="


class MeasurementError(Exception):
    """Base error for the decision latency measurement."""


class QuestionFileError(MeasurementError):
    """Raised when the question file is missing, unreadable, or empty."""


class UnknownUserError(MeasurementError):
    """Raised when ``--user-id`` names a user the repository does not have."""


@dataclass(frozen=True)
class ReaderCall:
    """One reader LLM call, as the reader client logged it."""

    call: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None


@dataclass
class Measurement:
    """Per-stage latency and reader usage for one run of one question."""

    question: str
    run: int
    stages: dict[str, float]
    arm: str
    degraded: list[str]
    calls: list[ReaderCall] = field(default_factory=list)


class ReaderCallCapture(logging.Handler):
    """Collects the per-call token lines the OpenRouter reader client logs.

    The reader client does not return usage, only logs it, so the log record
    is the one place tokens are exposed without changing the speech path.
    """

    def __init__(self) -> None:
        """Start with no captured calls.

        Raises:
            TypeError: Never.
        """
        super().__init__(level=logging.INFO)
        self._calls: list[ReaderCall] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep the record if it is a reader call line.

        Args:
            record: Any record from the reader client's logger.

        Raises:
            TypeError: Never; malformed records are skipped.
        """
        if not str(record.msg).startswith(_READER_LOG_PREFIX):
            return
        args = record.args if isinstance(record.args, tuple) else ()
        # Matches readers_llm: (call, model, latency_ms, prompt_tokens, completion_tokens).
        if len(args) != 5:
            return
        call, _model, latency_ms, prompt_tokens, completion_tokens = args
        self._calls.append(
            ReaderCall(str(call), float(latency_ms), prompt_tokens, completion_tokens)
        )

    def drain(self) -> list[ReaderCall]:
        """Return the calls captured since the last drain and forget them.

        Returns:
            Captured reader calls, in log order.

        Raises:
            TypeError: Never.
        """
        calls, self._calls = self._calls, []
        return calls


def load_questions(path: Path) -> list[str]:
    """Read the versioned question list.

    Args:
        path: Text file with one question per line; ``#`` lines are comments.

    Returns:
        The questions, in file order.

    Raises:
        QuestionFileError: If the file cannot be read or has no questions.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        logger.exception("question file unreadable: %s", path)
        raise QuestionFileError(f"cannot read {path}: {exc}") from exc
    questions = [
        line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")
    ]
    if not questions:
        raise QuestionFileError(f"no questions in {path}")
    return questions


def _parse_args() -> argparse.Namespace:
    """Parse command-line options.

    Returns:
        Parsed arguments.

    Raises:
        SystemExit: On invalid arguments or ``--help``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--user-id",
        type=uuid.UUID,
        default=None,
        help="User whose memory and theta load the dice; omit for a memory-free run.",
    )
    parser.add_argument("--questions", type=Path, default=_DEFAULT_QUESTIONS)
    parser.add_argument("--runs", type=int, default=3, help="Runs per question.")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Unrecorded runs first, so embedding-model load and TLS setup are not counted.",
    )
    return parser.parse_args()


async def _turn_memory(store: MemoryStore, transcript: str) -> TurnMemory:
    """Retrieve this turn's memory, degrading to memory-free like the voice path.

    Args:
        store: The session's loaded memory store.
        transcript: The question being decided.

    Returns:
        The turn's :class:`TurnMemory`; empty if retrieval failed.

    Raises:
        asyncio.CancelledError: If the run is cancelled.
    """
    try:
        return await store.for_turn(transcript)
    except (OSError, ValueError):
        logger.exception("memory retrieval failed; deciding memory-free")
        return TurnMemory()


def _degraded_readers(features: dict[str, FeatureValue]) -> list[str]:
    """Name the LLM reader features that fell back to zero-reliability priors.

    Args:
        features: The decision's raw feature vector.

    Returns:
        Sorted names of degraded LLM reader features (timeout or error).

    Raises:
        TypeError: Never.
    """
    return sorted(
        name
        for name, value in features.items()
        if (name == "stakes" or name.startswith(("u_", "gap_"))) and value.reliability == 0.0
    )


async def measure_once(
    question: str, run: int, user_id: uuid.UUID, store: MemoryStore, repo: Repository
) -> Measurement:
    """Decide one question exactly as ``DecisionProcessor._decide`` would.

    Each run is a first turn of a fresh session: no prior prosody, no
    baselines, no rephrase history — a plain status question out of the blue.

    Args:
        question: Transcript to decide.
        run: Run number, for the report.
        user_id: Whose theta loads the dice.
        store: The session's loaded memory store.
        repo: Repository for theta reads.

    Returns:
        The run's per-stage latencies, chosen arm and degraded readers.

    Raises:
        kairos.decision.orchestrator.OrchestratorError: If the prompt cannot
            be compiled.
        kairos.repository.RepositoryError: If theta cannot be read.
        kairos.config.ConfigError: If required settings are missing.
    """
    timing = SessionTimingTracker()
    started = time.perf_counter()
    memory = await _turn_memory(store, question)
    memory_ms = (time.perf_counter() - started) * 1000.0
    request = DecisionRequest(
        user_id=user_id,
        session_id=uuid.uuid4(),
        turn_index=0,
        turn=ReaderInput(
            transcript=question,
            facts=memory.facts,
            traits=memory.traits,
            prosody=timing.prosody(),
            turn_count=0,
            rephrase_rate=0.0,
            baselines=timing.baselines(),
        ),
        narrative=memory.narrative,
        relationship=RelationshipState(
            has_stated_history=memory.has_facts,
            challenge_rejected=False,
            broken_commitment=memory.broken_commitment,
        ),
    )
    decision = await decide(request, repo, persist=False)
    end_to_end_ms = (time.perf_counter() - started) * 1000.0
    stages = {**decision.stage_latency_ms, "memory": memory_ms, "end_to_end": end_to_end_ms}
    return Measurement(
        question=question,
        run=run,
        stages=stages,
        arm=decision.chosen_arm,
        degraded=_degraded_readers(decision.raw_features),
    )


def _fmt_tokens(calls: list[ReaderCall]) -> str:
    """Render per-call token usage for one run.

    Args:
        calls: The run's captured reader calls.

    Returns:
        ``name:prompt/completion`` pairs, space separated.

    Raises:
        TypeError: Never.
    """
    return " ".join(f"{c.call}:{c.prompt_tokens}/{c.completion_tokens}" for c in calls) or "none"


def report(measurements: list[Measurement]) -> None:
    """Log per-question totals, then median and worst case per stage.

    Args:
        measurements: Every recorded run.

    Raises:
        statistics.StatisticsError: If ``measurements`` is empty.
    """
    logger.info("per question (decide total ms, median / worst over runs):")
    questions = list(dict.fromkeys(m.question for m in measurements))
    for question in questions:
        totals = [m.stages["total"] for m in measurements if m.question == question]
        logger.info("  %8.1f / %8.1f  %s", statistics.median(totals), max(totals), question)

    logger.info("per stage over %d runs (ms):", len(measurements))
    logger.info("  %-11s %10s %10s", "stage", "median", "worst")
    for stage in _STAGES:
        values = [m.stages[stage] for m in measurements if stage in m.stages]
        if values:
            logger.info("  %-11s %10.1f %10.1f", stage, statistics.median(values), max(values))

    calls = [call for m in measurements for call in m.calls]
    for name in sorted({call.call for call in calls}):
        mine = [call for call in calls if call.call == name]
        prompt = [c.prompt_tokens for c in mine if c.prompt_tokens is not None]
        completion = [c.completion_tokens for c in mine if c.completion_tokens is not None]
        logger.info(
            "reader %-22s calls=%d latency_ms median=%.1f worst=%.1f "
            "prompt_tokens median=%s completion_tokens median=%s",
            name,
            len(mine),
            statistics.median(c.latency_ms for c in mine),
            max(c.latency_ms for c in mine),
            statistics.median(prompt) if prompt else "n/a",
            statistics.median(completion) if completion else "n/a",
        )

    degraded = [m for m in measurements if m.degraded]
    logger.info(
        "degraded runs (a reader hit the %dms timeout or errored): %d of %d",
        bandit_settings().reader_timeout_ms,
        len(degraded),
        len(measurements),
    )


async def main(args: argparse.Namespace, questions: list[str]) -> None:
    """Warm up, measure every question ``args.runs`` times, and report.

    Args:
        args: Parsed command-line options.
        questions: The questions to measure.

    Raises:
        UnknownUserError: If ``--user-id`` is not in the repository.
        MeasurementError: If a stage of the decision path fails.
        kairos.repository.RepositoryError: If the database is unreachable.
    """
    llm = openrouter_settings()
    readers = reader_settings()
    logger.info(
        "config: reader=%s temperature=%s max_tokens=%s samples=%d embedding=%s timeout_ms=%d",
        llm.model_reader,
        llm.reader_temperature,
        llm.reader_max_tokens,
        readers.interpretation_samples,
        readers.embedding_model,
        bandit_settings().reader_timeout_ms,
    )

    engine = build_engine()
    repo = PostgresRepository(build_session_factory(engine))
    capture = ReaderCallCapture()
    reader_logger = logging.getLogger(_READER_LOGGER)
    # Token lines are INFO; keep them even if LOG_LEVEL is quieter.
    reader_logger.setLevel(logging.INFO)
    reader_logger.addHandler(capture)
    try:
        if args.user_id is not None and await repo.get_user(args.user_id) is None:
            raise UnknownUserError(f"no user {args.user_id} in the repository")
        user_id = args.user_id or uuid.uuid4()
        # The voice path loads memory once per session; that one-off is not per turn.
        store = MemoryStore(repo, user_id)
        await store.load()

        for index in range(args.warmup):
            warm = await measure_once(questions[0], 0, user_id, store, repo)
            logger.info(
                "warmup %d (not counted): %s",
                index + 1,
                {name: round(value, 1) for name, value in warm.stages.items()},
            )
        capture.drain()

        measurements: list[Measurement] = []
        for number, question in enumerate(questions, start=1):
            for run in range(1, args.runs + 1):
                measurement = await measure_once(question, run, user_id, store, repo)
                measurement.calls = capture.drain()
                measurements.append(measurement)
                logger.info(
                    "q%02d run %d end_to_end=%.1fms readers=%.1fms arm=%s degraded=%s tokens=%s",
                    number,
                    run,
                    measurement.stages["end_to_end"],
                    measurement.stages["readers"],
                    measurement.arm,
                    measurement.degraded or "-",
                    _fmt_tokens(measurement.calls),
                )
        report(measurements)
    finally:
        reader_logger.removeHandler(capture)
        await engine.dispose()


if __name__ == "__main__":
    setup_logging()
    cli = _parse_args()
    asyncio.run(main(cli, load_questions(cli.questions)))
