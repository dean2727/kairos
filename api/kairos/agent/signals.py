"""In-session signal and response writes for the current turn (N11).

The bandit only learns from what the tape records, so everything the session
observes about how a response landed — the barge-in that cut it off, the
rephrase that says it missed, the latency it was delivered at, the completion
that says it was heard out — is written here against the turn's trace row.

A failed signal write must never take the conversation down with it: the
exception is logged and the turn continues, because a missing signal degrades
learning while a dropped call ends the relationship.
"""

import logging
import uuid

from kairos.models import Signal
from kairos.repository import Repository, RepositoryError

logger = logging.getLogger(__name__)

DETECTOR_BARGE_IN = "barge_in"
DETECTOR_REPHRASE = "rephrase"
DETECTOR_COMPLETED = "response_completed"
DETECTOR_FIRST_AUDIO = "first_audio_latency"
DETECTOR_ENDPOINT_DECISION = "endpoint_decision"
DETECTOR_SILENCE_RESUMED = "silence_resumed"
DETECTOR_SILENCE_ABANDONED = "silence_abandoned"


class TurnRecorder:
    """Writes signals and the delivered response for whichever turn is live.

    One instance per session. The decision processor binds each new trace id as
    it is created; the turn gate reports the delivery events against it.
    """

    def __init__(self, *, user_id: uuid.UUID, repo: Repository) -> None:
        """Create a recorder for one session.

        Args:
            user_id: Whose tape is being written.
            repo: Repository to write through.

        Raises:
            TypeError: If ``user_id`` is not a UUID.
        """
        self._user_id = user_id
        self._repo = repo
        self._trace_id: uuid.UUID | None = None

    @property
    def trace_id(self) -> uuid.UUID | None:
        """The trace currently being written about, if any."""
        return self._trace_id

    def bind(self, trace_id: uuid.UUID) -> None:
        """Point subsequent writes at a newly created trace row.

        Args:
            trace_id: The trace id for the turn now being answered.

        Raises:
            TypeError: If ``trace_id`` is not a UUID.
        """
        self._trace_id = trace_id

    async def _write(self, detector: str, payload: dict) -> None:
        """Write one signal, tolerating storage failure.

        Args:
            detector: Detector name.
            payload: Detector-specific measurements.

        Raises:
            RepositoryError: Never; storage failures are logged and swallowed
                so the conversation survives them.
        """
        if self._trace_id is None:
            logger.debug("dropping %s signal: no trace bound yet", detector)
            return
        signal = Signal(
            trace_id=self._trace_id,
            user_id=self._user_id,
            detector=detector,
            payload=payload,
        )
        try:
            await self._repo.add_signal(signal)
        except RepositoryError:
            logger.exception("could not write %s signal for trace %s", detector, self._trace_id)

    async def on_barge_in(self, ms_into_response: float | None) -> None:
        """Record that the user cut the bot off.

        Args:
            ms_into_response: How far into the response the interruption came.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        await self._write(DETECTOR_BARGE_IN, {"ms_into_response": ms_into_response})

    async def on_first_audio(self, latency_ms: float | None) -> None:
        """Record the speech-end to first-audio latency for this turn.

        Args:
            latency_ms: Measured latency, or ``None`` when unmeasurable.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        if latency_ms is None:
            return
        await self._write(DETECTOR_FIRST_AUDIO, {"latency_ms": latency_ms})

    async def on_response_completed(self) -> None:
        """Record that the response was heard out without interruption.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        await self._write(DETECTOR_COMPLETED, {})

    async def on_rephrase(self, similarity: float) -> None:
        """Record that this turn restated the previous one.

        Args:
            similarity: Word-level similarity to the previous turn.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        await self._write(DETECTOR_REPHRASE, {"similarity": similarity})

    async def on_endpoint_decision(
        self, *, source: str, silence_ms: float, completion_confidence: float | None
    ) -> None:
        """Record how an utterance boundary was reached.

        Args:
            source: ``model`` or ``ceiling``.
            silence_ms: Trailing silence at the boundary.
            completion_confidence: Smart Turn probability, if measured.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        await self._write(
            DETECTOR_ENDPOINT_DECISION,
            {
                "source": source,
                "silence_ms": silence_ms,
                "completion_confidence": completion_confidence,
            },
        )

    async def on_silence_resumed(self, *, held_ms: float, checkpoint_count: int) -> None:
        """Record that the user continued after Kairos held the floor open.

        Args:
            held_ms: Duration of the held silence.
            checkpoint_count: Checkpoints reached before speech resumed.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        await self._write(
            DETECTOR_SILENCE_RESUMED,
            {"held_ms": held_ms, "checkpoint_count": checkpoint_count},
        )

    async def on_silence_abandoned(self, *, held_ms: float, checkpoint_count: int) -> None:
        """Record that the silence ceiling closed an unfinished turn.

        Args:
            held_ms: Duration of the held silence.
            checkpoint_count: Checkpoints reached before the ceiling.

        Raises:
            RepositoryError: Never; see :meth:`_write`.
        """
        await self._write(
            DETECTOR_SILENCE_ABANDONED,
            {"held_ms": held_ms, "checkpoint_count": checkpoint_count},
        )

    async def attach_response(self, text: str) -> None:
        """Attach the spoken response to the current trace row.

        Args:
            text: What the model actually said.

        Raises:
            RepositoryError: Never; storage failures are logged and swallowed.
        """
        if self._trace_id is None or not text.strip():
            return
        try:
            await self._repo.update_trace_response(self._trace_id, text)
        except RepositoryError:
            logger.exception("could not attach response to trace %s", self._trace_id)
