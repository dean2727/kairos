"""The decision layer on the speech path (N9).

Readers fire speculatively while the user is still talking, so by the time the
mic closes the answer is usually already in hand. Deepgram may emit several
"final" transcripts for one utterance; this processor accumulates them and
decides once — after the talk toggle closes and the same aggregation window
the user aggregator uses — so the tape records one row per thing said, not one
row per pause.

The chosen playbook reaches the model as a system-instruction delta, which
leaves the conversation history untouched: each turn gets its own move without
rewriting what was already said.
"""

import asyncio
import logging
import uuid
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

from kairos.agent.acoustic import AcousticTracker
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.settings import AgentSettings, TurnMode, agent_settings
from kairos.agent.signals import TurnRecorder
from kairos.agent.text_similarity import normalize_words, word_similarity
from kairos.agent.turn_gate import TurnSettledFrame
from kairos.decision.orchestrator import Decision, DecisionRequest, RelationshipState, decide
from kairos.decision.readers_llm import ReaderLLMClient
from kairos.decision.readers_types import ReaderInput
from kairos.memory import MemoryStore, TurnMemory
from kairos.models import DecisionKind
from kairos.repository import Repository, RepositoryError
from kairos.sensei import SenseiCorpus

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0

# Arms that count as a challenge for the autonomy gate (constitution rule 5).
_CHALLENGE_ARMS = frozenset({"push_back"})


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
        acoustic: AcousticTracker | None = None,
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
        self._acoustic = acoustic or AcousticTracker()
        self._turn_index = 0
        self._rephrase_count = 0
        self._previous_transcript = ""
        self._speculation: _Speculation | None = None
        self._speculation_count = 0
        self._latest_interim = ""
        self._pending_parts: list[str] = []
        self._finalize_task: asyncio.Task | None = None
        self._listening = False
        self._held_stop: tuple[Frame, FrameDirection] | None = None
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

        if isinstance(frame, UserStartedSpeakingFrame):
            await self._on_turn_opened()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InterimTranscriptionFrame):
            self._maybe_speculate(frame.text)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, TranscriptionFrame):
            await self._on_final(frame)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, UserStoppedSpeakingFrame) and (
            self._settings.turn_mode is TurnMode.PUSH_TO_TALK
            or direction is FrameDirection.DOWNSTREAM
        ):
            await self._hold_stop_until_settled(frame, direction)
            return

        await self.push_frame(frame, direction)

    async def _on_turn_opened(self) -> None:
        """Start a new listening window, settling any unfinished prior turn first.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if self._finalize_task is not None or self._pending_parts or self._held_stop is not None:
            await self._cancel_finalize()
            await self._settle_turn()
            await self._release_held_stop()
        self._listening = True
        self._speculation_count = 0
        self._latest_interim = ""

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
            self._latest_interim = ""
        if self._held_stop is not None:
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
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            raise
        self._finalize_task = None
        await self._settle_turn()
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

    def _partial_transcript(self) -> str:
        """Combine finalized segments with the current interim segment.

        Returns:
            Best available transcript for a still-open turn.

        Raises:
            TypeError: If a stored segment is not text.
        """
        return " ".join(
            part for part in (*self._pending_parts, self._latest_interim) if part.strip()
        )

    def _reader_input(
        self, transcript: str, rephrase_rate: float, memory: TurnMemory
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

        Returns:
            The turn's :class:`ReaderInput`.

        Raises:
            pydantic.ValidationError: If a measurement is not coercible.
        """
        return ReaderInput(
            transcript=transcript,
            facts=memory.facts,
            traits=memory.traits,
            prosody=self._timing.prosody(self._acoustic.snapshot()),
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
        )
        logger.debug(
            "relationship inputs: has_stated_history=%s challenge_rejected=%s broken_commitment=%s",
            state.has_stated_history,
            state.challenge_rejected,
            state.broken_commitment,
        )
        return state

    def _request(
        self,
        transcript: str,
        rephrase_rate: float,
        memory: TurnMemory,
        *,
        decision_kind: DecisionKind = DecisionKind.UTTERANCE,
    ) -> DecisionRequest:
        """Build the decision request for one read of this turn.

        Args:
            transcript: The text being read.
            rephrase_rate: This session's rephrase rate including this turn.
            memory: What this turn retrieved from the memory layer.

        Returns:
            The :class:`DecisionRequest` to hand the orchestrator.

        Raises:
            pydantic.ValidationError: If a field cannot be coerced.
        """
        return DecisionRequest(
            user_id=self._user_id,
            session_id=self._session_id,
            turn_index=self._turn_index,
            decision_kind=decision_kind,
            turn=self._reader_input(transcript, rephrase_rate, memory),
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

    async def _decide(
        self,
        transcript: str,
        rephrase_rate: float,
        *,
        decision_kind: DecisionKind = DecisionKind.UTTERANCE,
    ) -> Decision:
        """Run one decision without writing it to the tape.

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
        memory = await self._turn_memory(transcript)
        return await decide(
            self._request(
                transcript,
                rephrase_rate,
                memory,
                decision_kind=decision_kind,
            ),
            self._repo,
            loaded_corpus=self._corpus,
            client=self._reader_client,
            model_slug=self._model_slug,
            persist=False,
        )

    def _maybe_speculate(self, transcript: str) -> None:
        """Start reading an interim transcript if it has enough to read.

        Args:
            transcript: The interim text.

        Raises:
            RuntimeError: If the processor's task manager is not set up yet.
        """
        self._latest_interim = transcript
        if self._speculation is not None:
            return
        if self._speculation_count >= self._settings.speculative_max_reads:
            return
        if len(normalize_words(transcript)) < self._settings.speculative_min_words:
            return
        rephrase_rate = self._rephrase_rate(self._is_rephrase(transcript))
        self._speculation = _Speculation(
            transcript=transcript,
            task=self.create_task(self._decide(transcript, rephrase_rate), "speculative_decision"),
        )
        self._speculation_count += 1
        logger.debug("speculative read started on %d chars", len(transcript))

    async def refresh_speculation(self) -> None:
        """Re-read at a natural pause when enough new words have arrived.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        transcript = self._partial_transcript()
        previous = "" if self._speculation is None else self._speculation.transcript
        delta = len(normalize_words(transcript)) - len(normalize_words(previous))
        if not transcript or delta < self._settings.speculative_min_word_delta:
            return
        await self._cancel_speculation()
        self._maybe_speculate(transcript)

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

    async def _settle_turn(self, *, inject_settings: bool = True) -> Decision | None:
        """Decide the closed utterance once, and record it.

        Settling is reported upstream either way, so the turn gate can tell
        the client whether an answer is coming or the turn was empty.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        transcript = self._joined_transcript()
        self._pending_parts = []
        if not transcript:
            await self._cancel_speculation()
            logger.debug("closed turn had no transcript; nothing to decide")
            await self.push_frame(TurnSettledFrame(has_content=False), FrameDirection.UPSTREAM)
            return None

        is_rephrase = self._is_rephrase(transcript)
        rephrase_rate = self._rephrase_rate(is_rephrase)

        decision = await self._resolve(transcript, rephrase_rate)
        timings = self._timing.prosody(self._acoustic.snapshot())
        self._timing.commit(timings)

        if decision is not None:
            # The delta only replaces the system instruction, so the playbook
            # for this turn lands without touching the conversation history.
            if inject_settings:
                await self.push_frame(
                    LLMUpdateSettingsFrame(
                        delta=LLMSettings(system_instruction=decision.system_prompt)
                    ),
                    FrameDirection.DOWNSTREAM,
                )
            await self._record(decision, transcript, is_rephrase)
            if decision.chosen_arm in _CHALLENGE_ARMS:
                # Subsequent turns may not repeat this challenge as pressure.
                self._challenge_rejected = True

        self._turn_index += 1
        self._rephrase_count += int(is_rephrase)
        self._previous_transcript = transcript
        # Even a failed decision proceeds to the LLM on the previous prompt,
        # so an answer is coming either way.
        await self.push_frame(TurnSettledFrame(has_content=True), FrameDirection.UPSTREAM)
        return decision

    async def prepare_context(self) -> Decision | None:
        """Settle the current smart-turn utterance before LLM context runs.

        Returns:
            The decision whose prompt must be installed, or ``None`` on a
            degraded/empty turn.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await self._cancel_finalize()
        return await self._settle_turn(inject_settings=False)

    async def decide_silence_checkpoint(self) -> Decision | None:
        """Draw one silence arm without closing the current user turn.

        Returns:
            A persisted silence-checkpoint decision, or ``None`` when there is
            not enough transcript to read.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        transcript = self._partial_transcript()
        if not transcript:
            return None
        try:
            decision = await self._decide(
                transcript,
                self._rephrase_rate(self._is_rephrase(transcript)),
                decision_kind=DecisionKind.SILENCE_CHECKPOINT,
            )
        except Exception:
            logger.exception("silence checkpoint decision failed; holding silence")
            return None
        await self._record(decision, transcript, False)
        return decision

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
            await self._recorder.attach_response("".join(self._parts).strip())
            self._parts = []
        elif self._capturing and isinstance(frame, TextFrame):
            self._parts.append(frame.text)

        await self.push_frame(frame, direction)
