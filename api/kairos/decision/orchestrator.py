"""N7 decision orchestrator: the whole pre-speech path as one function.

``decide`` runs readers (N4) -> calibration (N5) -> constitution gate and
Thompson draw (N6) -> compiled system prompt, records latency per stage, and
returns a :class:`Decision` that is also the first half of a trace row (which
it writes through the repository before returning).

Standing rule 9 lives here: facts and traits reach the readers, but the
narrative is passed only to the system prompt — expression, never perception.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kairos.config import openrouter_settings
from kairos.decision.bandit import choose_arm
from kairos.decision.calibration import CalibrationRegistry, default_registry
from kairos.decision.gate import GateContext, gate_settings
from kairos.decision.readers import ReaderInput, extract_features
from kairos.decision.readers_llm import ReaderLLMClient, load_prompt
from kairos.models import DecisionKind, FeatureValue, SILENCE_ARMS, SPEECH_ARMS, Trace
from kairos.repository import Repository
from kairos.sensei import SenseiCorpus, load_corpus

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_NAME = "system"


class OrchestratorError(Exception):
    """Base error for the decision orchestrator."""


class PlaybookMissingError(OrchestratorError):
    """Raised when the winning arm has no playbook in the loaded corpus."""


class PromptCompileError(OrchestratorError):
    """Raised when the system-prompt template cannot be rendered."""


class RelationshipState(BaseModel):
    """Gate inputs the caller knows and the readers cannot measure.

    Deliberately excludes stakes: stakes is measured by the readers and
    calibrated, never supplied by the caller.
    """

    model_config = ConfigDict(frozen=True)

    broken_commitment: bool = False
    has_stated_history: bool = True
    challenge_rejected: bool = False


class DecisionRequest(BaseModel):
    """Everything one turn needs to be decided.

    Attributes:
        user_id: Whose theta loads the dice.
        session_id: Conversation this turn belongs to.
        turn_index: Zero-based position of the turn in the session.
        turn: Reader input — transcript, retrieved facts/traits, timings,
            and this user's own baselines.
        narrative: Layer-3 synthesis for the system prompt only; it is never
            handed to the readers (standing rule 9).
        relationship: The non-measured gate inputs for this turn.
    """

    model_config = ConfigDict(frozen=True)

    user_id: uuid.UUID
    session_id: uuid.UUID
    turn_index: int = 0
    decision_kind: DecisionKind = DecisionKind.UTTERANCE
    turn: ReaderInput
    narrative: str | None = None
    relationship: RelationshipState = Field(default_factory=RelationshipState)


class Decision(BaseModel):
    """The layer's verdict for one turn, and the first half of its trace row."""

    model_config = ConfigDict(frozen=True)

    trace_id: uuid.UUID
    user_id: uuid.UUID
    session_id: uuid.UUID
    turn_index: int
    decision_kind: DecisionKind
    transcript: str
    raw_features: dict[str, FeatureValue]
    calibrated_features: dict[str, FeatureValue]
    calibration_versions: dict[str, str]
    gated_arms: list[str]
    draws: dict[str, float]
    chosen_arm: str
    corpus_hash: str
    system_prompt: str
    stage_latency_ms: dict[str, float]

    def to_trace(self) -> Trace:
        """Render this decision as the trace row it becomes.

        Returns:
            A :class:`kairos.models.Trace` with everything known at decision
            time; ``response`` and downstream signals are appended later.

        Raises:
            pydantic.ValidationError: If a field cannot be coerced (effectively
                never; this model is already validated).
        """
        return Trace(
            id=self.trace_id,
            user_id=self.user_id,
            session_id=self.session_id,
            turn_index=self.turn_index,
            decision_kind=self.decision_kind,
            transcript=self.transcript,
            raw_features=self.raw_features,
            calibrated_features=self.calibrated_features,
            calibration_versions=self.calibration_versions,
            gated_arms=self.gated_arms,
            draws=self.draws,
            chosen_arm=self.chosen_arm,
            corpus_hash=self.corpus_hash,
            stage_latency_ms=self.stage_latency_ms,
        )


@lru_cache
def _corpus_cached() -> SenseiCorpus:
    """Load the sensei corpus once per process.

    Returns:
        The loaded :class:`kairos.sensei.SenseiCorpus`.

    Raises:
        kairos.sensei.CorpusMissingError: If any corpus file is missing.
    """
    return load_corpus()


async def corpus() -> SenseiCorpus:
    """Return the cached sensei corpus without blocking the event loop.

    Returns:
        The process-wide corpus; the disk reads happen on the first call only.

    Raises:
        kairos.sensei.CorpusMissingError: If any corpus file is missing.
    """
    return await asyncio.to_thread(_corpus_cached)


@contextmanager
def _stage(latencies: dict[str, float], name: str) -> Iterator[None]:
    """Time one stage of the decision path into ``latencies``.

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


def _bullets(title: str, items: list[str]) -> str:
    """Render a titled bullet block, or nothing when there is nothing to say.

    Args:
        title: Section title.
        items: Lines to bullet.

    Returns:
        The rendered block, or an empty string when ``items`` is empty.

    Raises:
        TypeError: If ``items`` contains non-strings.
    """
    if not items:
        return ""
    return f"{title}\n" + "\n".join(f"- {item}" for item in items)


def _memory_block(turn: ReaderInput) -> str:
    """Render the retrieved facts and traits for the system prompt.

    Args:
        turn: The turn's reader input, carrying the retrieved memory.

    Returns:
        A "What you know about this person" section, or an empty string when
        no memory was retrieved.

    Raises:
        TypeError: If the memory fields hold non-strings.
    """
    blocks = [
        _bullets("Established about this person:", turn.facts),
        _bullets("Tendencies observed, with their exceptions:", turn.traits),
    ]
    body = "\n\n".join(block for block in blocks if block)
    return "" if not body else f"# What you know about this person\n\n{body}"


def _narrative_block(narrative: str | None) -> str:
    """Render the layer-3 narrative for the system prompt.

    Args:
        narrative: The current narrative synthesis, if one exists.

    Returns:
        A "How this relationship reads" section, or an empty string.

    Raises:
        TypeError: If ``narrative`` is neither a string nor ``None``.
    """
    if not narrative or not narrative.strip():
        return ""
    return f"# How this relationship reads so far\n\n{narrative.strip()}"


def compile_system_prompt(
    loaded: SenseiCorpus, arm: str, turn: ReaderInput, narrative: str | None
) -> str:
    """Compile the winning arm's playbook and the digest into a system prompt.

    Args:
        loaded: The sensei corpus supplying the constitution and playbooks.
        arm: The winning arm.
        turn: The turn's reader input, for the retrieved facts and traits.
        narrative: Layer-3 synthesis, expression-only.

    Returns:
        The fully rendered system prompt for the main model.

    Raises:
        PlaybookMissingError: If ``arm`` has no playbook in the corpus.
        PromptCompileError: If the template's placeholders do not match what
            is supplied (wraps ``KeyError``/``IndexError``).
        kairos.decision.readers_errors.PromptNotFoundError: If the template
            file is missing.
    """
    playbook = loaded.playbooks.get(arm)
    if playbook is None:
        raise PlaybookMissingError(f"no playbook for arm {arm!r} in the loaded corpus")
    try:
        return load_prompt(_SYSTEM_PROMPT_NAME).format(
            constitution=loaded.constitution.strip(),
            playbook=playbook.strip(),
            memory_block=_memory_block(turn),
            narrative_block=_narrative_block(narrative),
        )
    except (KeyError, IndexError) as exc:
        logger.exception("system prompt template does not match the supplied fields")
        raise PromptCompileError(f"system prompt render failed: {exc}") from exc


def _gate_context(
    calibrated: dict[str, FeatureValue], relationship: RelationshipState
) -> GateContext:
    """Build the gate context from calibrated features plus caller state.

    Args:
        calibrated: The calibrated feature vector.
        relationship: The non-measured gate inputs.

    Returns:
        The :class:`kairos.decision.gate.GateContext` for this turn.

    Raises:
        kairos.config.ConfigError: If gate settings fail validation.
    """
    threshold = gate_settings().high_stakes_threshold
    stakes = calibrated.get("stakes")
    # A degraded stakes reader must not buy exploration: with no measurement,
    # treat the turn as high-stakes rather than trusting the mid-scale prior.
    value = stakes.value if stakes is not None and stakes.reliability > 0.0 else threshold
    return GateContext(stakes=value, **relationship.model_dump())


async def decide(
    request: DecisionRequest,
    repo: Repository,
    *,
    loaded_corpus: SenseiCorpus | None = None,
    registry: CalibrationRegistry | None = None,
    client: ReaderLLMClient | None = None,
    model_slug: str | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    persist: bool = True,
) -> Decision:
    """Decide one turn end to end and write its trace row.

    Args:
        request: The turn to decide.
        repo: Repository holding theta and the tape.
        loaded_corpus: Sensei corpus override; defaults to the process-wide
            cached corpus.
        registry: Calibration registry override; defaults to the process-wide
            registry so night refits apply automatically.
        client: Reader LLM client override (inject a mock in tests).
        model_slug: Model namespace the calibration curves are keyed under;
            defaults to the configured reader slug.
        rng: Injectable numpy generator for deterministic draws.
        seed: Seed for a fresh generator when ``rng`` is absent.
        persist: Whether to write the trace row here. Speculative callers pass
            ``False`` and write the row themselves once the turn is settled,
            so a bet that gets thrown away leaves nothing on the tape.

    Returns:
        The :class:`Decision` for this turn, whose trace row is already
        persisted unless ``persist`` was ``False``.

    Raises:
        PlaybookMissingError: If the winning arm has no playbook.
        PromptCompileError: If the system prompt cannot be rendered.
        kairos.decision.gate.GateError: If gating fails.
        kairos.decision.bandit.BanditInputError: If features are non-finite.
        kairos.repository.RepositoryError: On theta read or trace write failure.
        kairos.config.ConfigError: If required settings are missing.
        kairos.sensei.SenseiError: If the corpus cannot be loaded.
    """
    latencies: dict[str, float] = {}
    started = time.perf_counter()

    with _stage(latencies, "corpus"):
        sensei = loaded_corpus if loaded_corpus is not None else await corpus()
    slug = model_slug if model_slug is not None else openrouter_settings().model_reader
    curves = registry if registry is not None else default_registry()

    with _stage(latencies, "readers"):
        raw_features = await extract_features(request.turn, client=client)
    with _stage(latencies, "calibrate"):
        calibrated = curves.calibrate_all(raw_features, slug)
        versions = curves.versions(slug, sorted(calibrated))
    with _stage(latencies, "draw"):
        candidate_arms = (
            SILENCE_ARMS
            if request.decision_kind is DecisionKind.SILENCE_CHECKPOINT
            else SPEECH_ARMS
        )
        choice = await choose_arm(
            request.user_id,
            calibrated,
            _gate_context(calibrated, request.relationship),
            repo,
            constitution_text=sensei.constitution,
            rng=rng,
            seed=seed,
            candidate_arms=candidate_arms,
        )
    with _stage(latencies, "compile"):
        system_prompt = compile_system_prompt(
            sensei, choice.chosen_arm, request.turn, request.narrative
        )
    latencies["total"] = (time.perf_counter() - started) * 1000.0

    decision = Decision(
        trace_id=uuid.uuid4(),
        user_id=request.user_id,
        session_id=request.session_id,
        turn_index=request.turn_index,
        decision_kind=request.decision_kind,
        transcript=request.turn.transcript,
        raw_features=raw_features,
        calibrated_features=calibrated,
        calibration_versions=versions,
        gated_arms=choice.gated_arms,
        draws=choice.draws,
        chosen_arm=choice.chosen_arm,
        corpus_hash=sensei.content_hash,
        system_prompt=system_prompt,
        stage_latency_ms=latencies,
    )

    # Persistence is timed separately: it is the tape's cost, not the
    # decision's, and only the latter is on the 300ms speech path.
    persist_ms = 0.0
    if persist:
        persist_started = time.perf_counter()
        await repo.insert_trace(decision.to_trace())
        persist_ms = (time.perf_counter() - persist_started) * 1000.0

    logger.info(
        "decision user=%s session=%s turn=%d arm=%s feasible=%d stages=%s persist_ms=%.1f",
        request.user_id,
        request.session_id,
        request.turn_index,
        choice.chosen_arm,
        len(choice.gated_arms),
        {name: round(value, 1) for name, value in latencies.items()},
        persist_ms,
    )
    return decision
