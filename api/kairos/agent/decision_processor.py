"""The decision layer on the speech path (N9).

Readers fire speculatively while the user is still talking, so by the time the
mic closes the answer is usually already in hand. Deepgram may emit several
"final" transcripts for one utterance; this processor accumulates them and
decides once — after the talk toggle closes and the same aggregation window
the user aggregator uses — so the tape records one row per thing said, not one
row per pause. A turn reopened before it was answered is folded into the new
one, so what the person said before and after the interruption is one turn.

The chosen playbook reaches the model as a system-instruction delta, which
leaves the conversation history untouched: each turn gets its own move without
rewriting what was already said.

Where Kairos ends the turn, it may choose to hold silence: nothing is said, the
turn reopens, and what the person says next joins what they already said. What
they do next (go on, say nothing, or ask "hello?") is written as that choice's
outcome.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMUpdateSettingsFrame,
    TextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import LLMSettings

from kairos.agent.lookups import LookupCoordinator
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.settings import AgentSettings, agent_settings
from kairos.agent.signals import (
    DETECTOR_SILENCE_EXPIRED,
    DETECTOR_SILENCE_PROMPTED,
    DETECTOR_SILENCE_RESUMED,
    TurnRecorder,
)
from kairos.agent.text_similarity import normalize_words, word_similarity
from kairos.agent.turn_gate import HoldSilenceFrame, TentativeTurnFrame, TurnSettledFrame
from kairos.context.session import ContextSession, TurnContext
from kairos.decision.orchestrator import (
    Decision,
    DecisionRequest,
    RelationshipState,
    append_blocks,
    decide,
    focus_block,
    pending_result_block,
    prefetched_block,
    tools_block,
)
from kairos.decision.readers_llm import ReaderLLMClient
from kairos.decision.readers_types import ReaderInput
from kairos.memory import MemoryStore, TurnMemory
from kairos.models import HOLD_SILENCE, FeatureValue
from kairos.repository import Repository, RepositoryError
from kairos.sensei import SenseiCorpus

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0

# Arms that count as a challenge for the autonomy gate (constitution rule 5).
_CHALLENGE_ARMS = frozenset({"push_back"})


@dataclass
class _Hold:
    """A held silence waiting to see what the person does next."""

    trace_id: uuid.UUID
    parts: int
    started: float


@dataclass
class _Speculation:
    """A decision already in flight for a transcript we have not settled yet."""

    transcript: str
    task: asyncio.Task


class DecisionProcessor(FrameProcessor):
    """Resolves the per-turn decision between STT and the LLM.

    Placed after the STT service and before the user context aggregator, so the
    system-instruction delta is in the LLM's hands before the aggregator ends
    the turn and triggers inference.
    """

    def __init__(
        self,
        *,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        repo: Repository,
        timing: SessionTimingTracker,
        recorder: TurnRecorder,
        settings: AgentSettings | None = None,
        corpus: SenseiCorpus | None = None,
        reader_client: ReaderLLMClient | None = None,
        model_slug: str | None = None,
        memory: MemoryStore | None = None,
        lookups: LookupCoordinator | None = None,
        llm: FrameProcessor | None = None,
        context: ContextSession | None = None,
        first_turn_index: int = 0,
        heard: Callable[[str], Awaitable[bool]] | None = None,
        can_hold_silence: bool = False,
        **kwargs,
    ) -> None:
        """Wire the decision layer into a session's pipeline.

        Args:
            user_id: Whose theta loads the dice.
            session_id: Conversation these turns belong to.
            repo: Repository for theta and the tape.
            timing: Session timing tracker feeding the prosody slots.
            recorder: Writer for this session's signals and responses.
            settings: Agent settings; loaded from the environment when omitted.
            corpus: Sensei corpus override; the orchestrator's process-wide
                cache is used when omitted.
            reader_client: Reader LLM client override (inject a mock in tests).
            model_slug: Model namespace the calibration curves are keyed under;
                defaults to the configured reader slug.
            memory: Memory store override (inject a fake in tests); defaults
                to this user's digests, loaded lazily on the first decision.
            lookups: The session's lookup coordinator, when tools are on
                offer. Omitted, turns are decided exactly as before.
            llm: The model service. Given, each turn's instruction is queued
                on it directly, which fixes its order against the turn's
                inference. Omitted, the instruction travels down the pipeline.
            context: The session's view of Dean's workspace, when the context
                sources are on.
            first_turn_index: Index the first turn gets. Above zero when an
                earlier conversation is being continued.
            heard: Told what a tentative turn has transcribed so far; says
                whether it is now a real turn (the gate's ``hear_words``).
                Omitted, every turn is real from the start.
            can_hold_silence: Whether staying quiet is on offer. Only where
                Kairos ends the turn, so the person is not left holding a
                talk button waiting for an answer that is not coming.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            kairos.config.ConfigError: If agent settings fail validation.
        """
        super().__init__(**kwargs)
        self._user_id = user_id
        self._session_id = session_id
        self._repo = repo
        self._timing = timing
        self._recorder = recorder
        self._settings = settings or agent_settings()
        self._corpus = corpus
        self._reader_client = reader_client
        self._model_slug = model_slug
        self._memory = memory if memory is not None else MemoryStore(repo, user_id)
        self._lookups = lookups
        self._llm = llm
        self._context = context
        self._turn_index = first_turn_index
        self._rephrase_count = 0
        self._previous_transcript = ""
        self._speculation: _Speculation | None = None
        self._pending_parts: list[str] = []
        self._finalize_task: asyncio.Task | None = None
        self._listening = False
        self._held_stop: tuple[Frame, FrameDirection] | None = None
        self._committing = False
        self._heard = heard
        # A turn opened over a reply: its finals wait here until words confirm it.
        self._tentative = False
        self._tentative_from = 0
        self._held_finals: list[tuple[Frame, FrameDirection]] = []
        self._can_hold_silence = can_hold_silence
        self._hold: _Hold | None = None
        # Set after a push_back turn so later turns can close the matter.
        self._challenge_rejected = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Accumulate finals, settle once per closed mic turn, forward everything.

        The user-stopped frame is held until the turn is decided, so the
        aggregator's end-of-turn (and the LLM dispatch it triggers) cannot race
        ahead of the playbook delta.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.

        Raises:
            kairos.config.ConfigError: If settings needed mid-turn are invalid.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, TentativeTurnFrame):
            self._on_tentative(frame)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, UserStartedSpeakingFrame):
            await self._on_turn_opened()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InterimTranscriptionFrame):
            if self._tentative and await self._confirmed_by(frame.text):
                await self._confirm_tentative()
            self._maybe_speculate(frame.text)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, TranscriptionFrame):
            await self._on_final(frame)
            if self._tentative and not await self._confirmed_by(self._tentative_text()):
                self._held_finals.append((frame, direction))
                return
            await self._confirm_tentative()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, UserStoppedSpeakingFrame):
            # A drop arrives as its own frame first; reaching here, the turn counts.
            await self._confirm_tentative()
            await self._hold_stop_until_settled(frame, direction)
            return

        await self.push_frame(frame, direction)

    def _on_tentative(self, frame: TentativeTurnFrame) -> None:
        """Start holding a turn opened over a reply, or drop it if it heard nothing.

        Args:
            frame: The gate's notice.

        Raises:
            Exception: Never.
        """
        if frame.opened:
            self._tentative = True
            self._tentative_from = len(self._pending_parts)
            self._held_finals = []
            return
        if self._tentative:
            # Only the reply's echo or no words at all: none of it was the person.
            del self._pending_parts[self._tentative_from :]
            self._held_finals = []
            self._tentative = False
            logger.debug("tentative turn dropped; its finals never reach the model")

    def _tentative_text(self) -> str:
        """Join what the open tentative turn has transcribed.

        Returns:
            The tentative turn's finals so far.

        Raises:
            TypeError: If a pending part is not a string.
        """
        return " ".join(self._pending_parts[self._tentative_from :])

    async def _confirmed_by(self, text: str) -> bool:
        """Ask the gate whether this transcript makes the tentative turn real.

        Args:
            text: What the tentative turn has transcribed.

        Returns:
            ``True`` when the turn is real (the reply was cut off).

        Raises:
            kairos.repository.RepositoryError: If the barge-in signal cannot be
                written.
        """
        return self._heard is None or await self._heard(text)

    async def _confirm_tentative(self) -> None:
        """Treat the open tentative turn as real and release its held finals.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if not self._tentative:
            return
        self._tentative = False
        held = self._held_finals
        self._held_finals = []
        for frame, direction in held:
            await self.push_frame(frame, direction)

    async def _on_turn_opened(self) -> None:
        """Start a new listening window, folding in a prior turn not yet answered.

        The prior turn's stop never reaches the aggregator, so its words and
        this turn's reach the model as one message. Once a settle is already
        recording its turn it is left to finish; only its stop is withheld.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        task = self._finalize_task
        self._finalize_task = None
        self._held_stop = None
        if task is not None and not self._committing:
            await self.cancel_task(task)
            logger.info("turn reopened before it was answered; folding it into this one")
        self._listening = True
        if self._context is not None:
            # Refreshed while the person speaks, so the read of the turn waits on nothing.
            self._context.warm()

    async def _on_final(self, frame: TranscriptionFrame) -> None:
        """Fold one Deepgram final into the open utterance without settling yet.

        Args:
            frame: The final transcription frame.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        self._timing.observe_transcript(frame)
        text = frame.text.strip()
        if text:
            self._pending_parts.append(text)
        if self._held_stop is not None and not self._committing:
            # A late final arrived while the stop was held — wait again so it joins.
            held_frame, held_direction = self._held_stop
            await self._hold_stop_until_settled(held_frame, held_direction)

    async def _hold_stop_until_settled(self, frame: Frame, direction: FrameDirection) -> None:
        """Wait out late finals, decide, then release the stop downstream.

        Args:
            frame: The user-stopped frame to hold.
            direction: Direction it should eventually travel.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        self._listening = False
        await self._cancel_finalize()
        self._held_stop = (frame, direction)
        delay = self._settings.turn_stop_aggregation_ms / _MS_PER_S
        self._finalize_task = self.create_task(
            self._finalize_then_release_stop(delay), "finalize_turn"
        )

    async def _finalize_then_release_stop(self, delay_s: float) -> None:
        """Collect late finals, settle, then let the aggregator see the stop.

        Args:
            delay_s: How long to wait for late finals (mirrors the aggregator).

        Raises:
            asyncio.CancelledError: When a newer turn cancels this settle.
        """
        await asyncio.sleep(delay_s)
        await self._settle_turn()
        if self._finalize_task is asyncio.current_task():
            # Not reopened meanwhile: this settle still owns the held stop.
            self._finalize_task = None
            await self._release_held_stop()

    async def _release_held_stop(self) -> None:
        """Forward a held user-stopped frame, if one is waiting.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        held = self._held_stop
        self._held_stop = None
        if held is not None:
            frame, direction = held
            await self.push_frame(frame, direction)

    async def _cancel_finalize(self) -> None:
        """Cancel a pending settle, if one is waiting.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        task = self._finalize_task
        self._finalize_task = None
        if task is not None:
            await self.cancel_task(task)

    def _joined_transcript(self) -> str:
        """Join the finals collected for the open utterance.

        Returns:
            The utterance text, or an empty string when nothing was said.

        Raises:
            TypeError: If a pending part is not a string.
        """
        return " ".join(part for part in self._pending_parts if part)

    def _reader_input(
        self,
        transcript: str,
        rephrase_rate: float,
        memory: TurnMemory,
        turn_context: TurnContext | None = None,
    ) -> ReaderInput:
        """Assemble what the readers may inspect for this turn.

        Retrieved facts and traits enable the memory-conditioned
        interpretation tiers; empty lists mean those tiers are skipped rather
        than fed placeholders. The narrative is deliberately absent here —
        it never conditions perception (standing rule 9).

        Args:
            transcript: The text being read.
            rephrase_rate: Share of this session's turns that restated the
                previous one, including this turn.
            memory: What this turn retrieved from the memory layer.
            turn_context: What the context plane read for this turn, if its
                sources are on. It feeds the context interpretation tier.

        Returns:
            The turn's :class:`ReaderInput`.

        Raises:
            pydantic.ValidationError: If a measurement is not coercible.
        """
        tiered = turn_context is not None and self._context.settings.context_reader_tier
        return ReaderInput(
            transcript=transcript,
            context=turn_context.lines if tiered else [],
            facts=memory.facts,
            traits=memory.traits,
            prosody=self._timing.prosody(),
            turn_count=self._turn_index,
            rephrase_rate=rephrase_rate,
            baselines=self._timing.baselines(),
        )

    def _relationship(self, memory: TurnMemory) -> RelationshipState:
        """Build the non-measured gate inputs for this turn.

        ``broken_commitment`` is attested by the memory layer: a broken
        commitment fact relevant to this turn's topic. ``has_stated_history``
        now spans sessions — attested facts ground a challenge even on a
        session's first turn.

        Args:
            memory: What this turn retrieved from the memory layer.

        Returns:
            The turn's :class:`RelationshipState`.

        Raises:
            pydantic.ValidationError: If a field cannot be coerced.
        """
        state = RelationshipState(
            has_stated_history=self._turn_index > 0 or memory.has_facts,
            challenge_rejected=self._challenge_rejected,
            broken_commitment=memory.broken_commitment,
            can_hold_silence=self._can_hold_silence and not self._hold_ran_out(),
        )
        logger.debug(
            "relationship inputs: has_stated_history=%s challenge_rejected=%s broken_commitment=%s",
            state.has_stated_history,
            state.challenge_rejected,
            state.broken_commitment,
        )
        return state

    def _hold_ran_out(self) -> bool:
        """Say whether the last hold ended with nothing more said.

        Holding again then would only leave the person waiting longer.

        Returns:
            ``True`` while a hold is open and no words have followed it.

        Raises:
            Exception: Never.
        """
        return self._hold is not None and len(self._pending_parts) <= self._hold.parts

    def _request(
        self,
        transcript: str,
        rephrase_rate: float,
        memory: TurnMemory,
        turn_context: TurnContext | None = None,
    ) -> DecisionRequest:
        """Build the decision request for one read of this turn.

        Args:
            transcript: The text being read.
            rephrase_rate: This session's rephrase rate including this turn.
            memory: What this turn retrieved from the memory layer.
            turn_context: What the context plane read for this turn, if any.

        Returns:
            The :class:`DecisionRequest` to hand the orchestrator.

        Raises:
            pydantic.ValidationError: If a field cannot be coerced.
        """
        return DecisionRequest(
            user_id=self._user_id,
            session_id=self._session_id,
            turn_index=self._turn_index,
            turn=self._reader_input(transcript, rephrase_rate, memory, turn_context),
            narrative=memory.narrative,
            relationship=self._relationship(memory),
        )

    async def _turn_memory(self, transcript: str) -> TurnMemory:
        """Retrieve this turn's memory, degrading to memory-free on failure.

        The store loads once per session (digests only change overnight);
        per-turn work is one transcript embedding and in-process ranking.

        Args:
            transcript: The text being read.

        Returns:
            The turn's :class:`TurnMemory`; empty if retrieval failed.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        try:
            if not self._memory.loaded:
                await self._memory.load()
            return await self._memory.for_turn(transcript)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("memory retrieval failed; deciding memory-free")
            return TurnMemory()

    async def _decide(self, transcript: str, rephrase_rate: float) -> Decision:
        """Run one decision without writing it to the tape.

        With tools on offer, the lookups that can be chosen from the words
        alone start here, at the same moment as the readers, so they overlap
        a wait the turn already has (plan 003, decision 2).

        Args:
            transcript: The text to read.
            rephrase_rate: This session's rephrase rate including this turn.

        Returns:
            The resulting :class:`Decision`; with tools on offer, its prompt
            also carries the tool guidance and whatever was read up front.

        Raises:
            kairos.decision.orchestrator.OrchestratorError: If the prompt
                cannot be compiled.
            kairos.repository.RepositoryError: If theta cannot be read.
            kairos.config.ConfigError: If required settings are missing.
        """
        if self._lookups is None:
            return await self._read(transcript, rephrase_rate)
        decision, found = await asyncio.gather(
            self._read(transcript, rephrase_rate), self._lookups.prefetch(transcript)
        )
        return decision.model_copy(
            update={
                "system_prompt": append_blocks(
                    decision.system_prompt, tools_block(), prefetched_block(found.texts)
                ),
                "stage_latency_ms": {**decision.stage_latency_ms, "prefetch": found.elapsed_ms},
            }
        )

    async def _read(self, transcript: str, rephrase_rate: float) -> Decision:
        """Retrieve memory, run the readers, and draw the move for one transcript.

        Args:
            transcript: The text to read.
            rephrase_rate: This session's rephrase rate including this turn.

        Returns:
            The resulting :class:`Decision`.

        Raises:
            kairos.decision.orchestrator.OrchestratorError: If the prompt
                cannot be compiled.
            kairos.repository.RepositoryError: If theta cannot be read.
            kairos.config.ConfigError: If required settings are missing.
        """
        # Read against the workspace first: the project read feeds the readers.
        turn_context = None if self._context is None else self._context.prepare(transcript)
        memory = await self._turn_memory(transcript)
        decision = await decide(
            self._request(transcript, rephrase_rate, memory, turn_context),
            self._repo,
            loaded_corpus=self._corpus,
            client=self._reader_client,
            model_slug=self._model_slug,
            persist=False,
        )
        if turn_context is None:
            return decision
        resolution = turn_context.resolution
        # On the tape, not in phi: the bandit cannot yet learn from how sure the
        # project read was, but the night shift will need it (plan 003, 4.5).
        confidence = FeatureValue(
            value=min(resolution.margin, 1.0),
            reliability=1.0 if resolution.candidates else 0.0,
        )
        return decision.model_copy(
            update={
                "system_prompt": append_blocks(
                    decision.system_prompt, focus_block(turn_context.lines)
                ),
                "raw_features": {**decision.raw_features, "project_confidence": confidence},
                "calibrated_features": {
                    **decision.calibrated_features,
                    "project_confidence": confidence,
                },
            }
        )

    def _maybe_speculate(self, transcript: str) -> None:
        """Start reading an interim transcript if it has enough to read.

        Args:
            transcript: The interim text.

        Raises:
            RuntimeError: If the processor's task manager is not set up yet.
        """
        if self._speculation is not None:
            return
        if len(normalize_words(transcript)) < self._settings.speculative_min_words:
            return
        rephrase_rate = self._rephrase_rate(self._is_rephrase(transcript))
        self._speculation = _Speculation(
            transcript=transcript,
            task=self.create_task(self._decide(transcript, rephrase_rate), "speculative_decision"),
        )
        logger.debug("speculative read started on %d chars", len(transcript))

    def _is_rephrase(self, transcript: str) -> bool:
        """Judge whether this turn restates the previous one.

        Args:
            transcript: This turn's text.

        Returns:
            ``True`` when the words barely moved from the previous turn.

        Raises:
            TypeError: If ``transcript`` is not a string.
        """
        if not self._previous_transcript:
            return False
        similarity = word_similarity(self._previous_transcript, transcript)
        return similarity >= self._settings.rephrase_similarity_threshold

    def _rephrase_rate(self, current_is_rephrase: bool) -> float:
        """Compute the session's rephrase rate including the current turn.

        Args:
            current_is_rephrase: Whether this turn restates the previous one.

        Returns:
            Share of turns so far that were rephrases.

        Raises:
            ZeroDivisionError: Never; the denominator counts this turn.
        """
        return (self._rephrase_count + int(current_is_rephrase)) / (self._turn_index + 1)

    async def _cancel_speculation(self) -> None:
        """Drop an in-flight speculative read, if any.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        speculation = self._speculation
        self._speculation = None
        if speculation is not None:
            await self.cancel_task(speculation.task)

    async def _resolve(self, transcript: str, rephrase_rate: float) -> Decision | None:
        """Get the decision for a settled transcript, reusing the bet if it held.

        Args:
            transcript: The final transcript.
            rephrase_rate: This session's rephrase rate including this turn.

        Returns:
            The turn's decision, or ``None`` if the layer failed and the turn
            has to proceed on the previous prompt.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        speculation = self._speculation
        self._speculation = None
        if speculation is not None:
            similarity = word_similarity(speculation.transcript, transcript)
            if similarity >= self._settings.material_change_threshold:
                try:
                    return await speculation.task
                except Exception:
                    logger.exception("speculative decision failed; re-reading the final transcript")
            else:
                logger.debug("final transcript moved (similarity %.2f); re-reading", similarity)
                await self.cancel_task(speculation.task)
        try:
            return await self._decide(transcript, rephrase_rate)
        except Exception:
            logger.exception("decision failed; continuing on the previous system prompt")
            return None

    async def _settle_turn(self) -> None:
        """Decide the closed utterance once, and record it.

        Settling is reported upstream either way, so the turn gate can tell
        the client whether an answer is coming or the turn was empty.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        transcript = self._joined_transcript()
        settled_parts = len(self._pending_parts)
        if not transcript:
            self._pending_parts = []
            await self._cancel_speculation()
            logger.debug("closed turn had no transcript; nothing to decide")
            await self.push_frame(TurnSettledFrame(has_content=False), FrameDirection.UPSTREAM)
            return

        is_rephrase = self._is_rephrase(transcript)
        rephrase_rate = self._rephrase_rate(is_rephrase)

        # Cancellable until here: a reopened turn keeps these parts and folds them in.
        decision = await self._resolve(transcript, rephrase_rate)
        self._committing = True
        try:
            await self._close_hold(settled_parts)
            if decision is not None and decision.chosen_arm == HOLD_SILENCE:
                await self._hold_silence(decision, transcript, settled_parts)
                return
            del self._pending_parts[:settled_parts]
            await self._commit_turn(decision, transcript, is_rephrase)
        finally:
            self._committing = False

    async def _hold_silence(self, decision: Decision, transcript: str, parts: int) -> None:
        """Say nothing, keep the words, and have the gate reopen the turn.

        No instruction is installed and the stop never reaches the aggregator,
        so the model is not asked anything. The trace row is written with no
        response; what follows the hold is its outcome.

        Args:
            decision: The turn's decision (``hold_silence``).
            transcript: What has been said so far.
            parts: How many finals that covers.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        settled = decision.model_copy(update={"transcript": transcript})
        try:
            await self._repo.insert_trace(settled.to_trace())
        except RepositoryError:
            logger.exception("could not write the hold %s; holding anyway", settled.trace_id)
        else:
            self._recorder.bind(settled.trace_id)
        self._hold = _Hold(trace_id=settled.trace_id, parts=parts, started=time.monotonic())
        self._turn_index += 1
        self._held_stop = None
        logger.info("holding silence on turn %d; the turn stays open", self._turn_index - 1)
        await self.push_frame(HoldSilenceFrame(), FrameDirection.UPSTREAM)

    async def _close_hold(self, settled_parts: int) -> None:
        """Write what followed an open hold, now that the turn is being decided again.

        Args:
            settled_parts: How many finals the turn being settled covers.

        Raises:
            RepositoryError: Never; write failures are logged by the recorder.
        """
        hold = self._hold
        if hold is None:
            return
        self._hold = None
        if self._recorder.trace_id != hold.trace_id:
            return
        waited_s = round(time.monotonic() - hold.started, 2)
        after = " ".join(self._pending_parts[hold.parts : settled_parts])
        words = normalize_words(after)
        if not words:
            detector = DETECTOR_SILENCE_EXPIRED
        elif " ".join(words) in self._prompt_phrases():
            detector = DETECTOR_SILENCE_PROMPTED
        else:
            detector = DETECTOR_SILENCE_RESUMED
        logger.info("after the held silence: %s (%d words, %.1fs)", detector, len(words), waited_s)
        await self._recorder.on_silence_outcome(
            detector, {"words": len(words), "waited_s": waited_s}
        )

    def _prompt_phrases(self) -> set[str]:
        """Normalize the configured "are you there?" phrases for matching.

        Returns:
            Each phrase as its normalized words joined by single spaces.

        Raises:
            TypeError: If a configured phrase is not a string.
        """
        return {" ".join(normalize_words(phrase)) for phrase in self._settings.hold_prompt_phrases}

    async def _commit_turn(
        self, decision: Decision | None, transcript: str, is_rephrase: bool
    ) -> None:
        """Install and record a decided turn, then report it settled.

        Args:
            decision: The turn's decision, or ``None`` if the layer failed.
            transcript: What was said.
            is_rephrase: Whether it restated the previous turn.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        timings = self._timing.prosody()
        self._timing.commit(timings)

        if self._context is not None:
            self._context.commit_turn(transcript)
        instruction = None if decision is None else self._turn_instruction(decision)
        if self._lookups is not None:
            self._lookups.note_turn(self._turn_index, instruction)

        if decision is not None and instruction is not None:
            await self._install(instruction)
            await self._record(decision, transcript, is_rephrase)
            if decision.chosen_arm in _CHALLENGE_ARMS:
                # Subsequent turns may not repeat this challenge as pressure.
                self._challenge_rejected = True

        self._turn_index += 1
        self._rephrase_count += int(is_rephrase)
        self._previous_transcript = transcript
        # Even a failed decision proceeds to the LLM on the previous prompt,
        # so an answer is coming either way.
        move = None if decision is None else decision.chosen_arm
        await self.push_frame(
            TurnSettledFrame(has_content=True, move=move), FrameDirection.UPSTREAM
        )

    async def _install(self, instruction: str) -> None:
        """Put this turn's instruction in force before the turn's inference can run.

        The delta only replaces the system instruction, so the playbook lands
        without touching the conversation history.

        Args:
            instruction: The system instruction for this turn.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        frame = LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=instruction))
        if self._llm is None:
            await self.push_frame(frame, FrameDirection.DOWNSTREAM)
            return
        # Sent down the pipeline, it can be overtaken by the turn-end (a system frame)
        # and the inference that triggers. On the model's own queue it is always first.
        await self._llm.queue_frame(frame)

    def _turn_instruction(self, decision: Decision) -> str:
        """Finish the turn's instruction with any lookup result still unspoken.

        A slow lookup that lands while the person is speaking triggers no
        reply of its own, so the reply to what they said has to carry it.

        Args:
            decision: The turn's decision.

        Returns:
            The instruction to install for this turn.

        Raises:
            kairos.decision.readers_errors.PromptNotFoundError: If the
                pending-result prompt file is missing.
        """
        if self._lookups is None:
            return decision.system_prompt
        waiting = self._lookups.take_landed()
        if not waiting:
            return decision.system_prompt
        logger.info(
            "[lookup] %d result(s) landed while the person was speaking; turn %d carries them",
            len(waiting),
            self._turn_index,
        )
        return append_blocks(decision.system_prompt, pending_result_block())

    async def _record(self, decision: Decision, transcript: str, is_rephrase: bool) -> None:
        """Write the turn's trace row and any signal it already carries.

        The trace records the final transcript even when the features came from
        a speculative read: reuse only happens when the two are not materially
        different, and the tape's job is to say what the person said.

        Args:
            decision: The turn's decision.
            transcript: The final transcript.
            is_rephrase: Whether this turn restated the previous one.

        Raises:
            RepositoryError: Never; a failed write is logged and the turn
                proceeds without learning from it.
        """
        settled = decision.model_copy(update={"transcript": transcript})
        try:
            await self._repo.insert_trace(settled.to_trace())
        except RepositoryError:
            logger.exception(
                "could not write trace %s; this turn will not be learned from", settled.trace_id
            )
            return
        self._recorder.bind(settled.trace_id)
        if is_rephrase:
            await self._recorder.on_rephrase(word_similarity(self._previous_transcript, transcript))

    async def cleanup(self) -> None:
        """Settle any leftover utterance before the processor goes away.

        Raises:
            asyncio.CancelledError: If teardown is itself cancelled.
        """
        await self._cancel_finalize()
        if self._pending_parts:
            await self._settle_turn()
        await self._release_held_stop()
        await super().cleanup()


class ResponseRecorder(FrameProcessor):
    """Captures what the model actually said, for the trace row (N11).

    Sits between the LLM and the TTS service so it sees the response text
    before synthesis consumes it.
    """

    def __init__(self, *, recorder: TurnRecorder, **kwargs) -> None:
        """Create the recorder.

        Args:
            recorder: Writer bound to the current turn's trace row.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If ``recorder`` is not a :class:`TurnRecorder`.
        """
        super().__init__(**kwargs)
        self._recorder = recorder
        self._parts: list[str] = []
        self._capturing = False
        self._last_reply = ""

    def reply_so_far(self) -> str:
        """Say what the current reply says so far, or the last one if none is running.

        Returns:
            The reply text; empty before the first reply.

        Raises:
            Exception: Never.
        """
        return "".join(self._parts) if self._capturing else self._last_reply

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Accumulate response text between the LLM's response boundaries.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.

        Raises:
            RepositoryError: Never; write failures are logged by the recorder.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._parts = []
            self._capturing = True
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._capturing = False
            self._last_reply = "".join(self._parts).strip()
            await self._recorder.attach_response(self._last_reply)
            self._parts = []
        elif self._capturing and isinstance(frame, TextFrame):
            self._parts.append(frame.text)

        await self.push_frame(frame, direction)
