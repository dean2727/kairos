"""N8/N9 acceptance check: the voice loop's turn-taking and decision wiring.

Runs with no network and no API keys (the reader LLM is mocked and the STT
service is only inspected, never connected):

    cd api && uv run python scripts/verify_agent.py

Checks:
    1. Deepgram is configured for measurement, not readability: ``filler_words``
       reaches the connect query, smart formatting and the profanity filter are
       off, interim results are on, and the model is one that supports fillers.
    2. A deliberately disfluent utterance produces a nonzero filler count, and a
       clean one produces zero — the failure mode being a cleaned transcript
       that reports zero forever.
    3. Unmeasured prosody stays absent instead of becoming a zero, and baselines
       only appear once there are two samples to build them from.
    4. Push-to-talk drives turn boundaries: press and release emit the turn
       frames in order and publish the client-facing turn states.
    5. Pressing while the bot speaks is a barge-in: it broadcasts an
       interruption and writes the friction signal with how far in it came.
    6. A response heard out to the end writes a completion signal, and
       speech-end to first-audio is measured per turn.
    7. A turn that transcribes to nothing returns the client to idle instead of
       leaving it waiting on an answer that is never coming.
    8. Readers fire speculatively on interims and the bet is reused when the
       final transcript did not materially move — one read, not two — with the
       settle time far under a cold read. The user-stopped frame is held until
       the playbook delta is pushed, so the aggregator cannot race ahead.
    9. A materially different final re-fires the readers; multiple finals for
       one utterance join into a single tape row.
    10. Cutting in: a press while the reply is still being prepared cancels it.
        A turn opened over a reply with ``wait_for_words`` leaves it alone for
        silence and for the reply's own echo, and cuts it off at real words.
    11. A turn reopened before it was answered is folded into the new one:
        one tape row, one stop reaching the aggregator.
    12. Holding silence: offered only where Kairos ends the turn; it asks the
        model nothing, reopens the turn, answers the whole thought once, and
        writes what followed (went on, or ran out) against the hold.
   10. The winning playbook reaches the model as a system-instruction delta
       ahead of the stop frame, so the move is chosen before dispatch.
   11. A turn that restates the previous one is logged as a rephrase.
"""

import asyncio
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMUpdateSettingsFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import QueuedFrameProcessor
from pipecat.workers.runner import WorkerRunner
from pydantic import BaseModel

from kairos.agent.decision_processor import DecisionProcessor
from kairos.agent.messages import TurnState
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.settings import AgentSettings
from kairos.agent.signals import (
    DETECTOR_BARGE_IN,
    DETECTOR_COMPLETED,
    DETECTOR_FIRST_AUDIO,
    DETECTOR_REPHRASE,
    DETECTOR_SILENCE_EXPIRED,
    DETECTOR_SILENCE_RESUMED,
    TurnRecorder,
)
from kairos.agent.stt import KairosDeepgramSTTService, build_stt_service, filler_words_query_param
from kairos.agent.turn_gate import HoldSilenceFrame, TentativeTurnFrame, TurnGate
from kairos.decision.gate import GateContext, feasible_arms
from kairos.decision.readers_llm import InterpretationSamples, StakesLabel
from kairos.logging_conf import setup_logging
from kairos.models import HOLD_SILENCE, ArmPosterior, Signal, Trace, User
from kairos.sensei import load_corpus

logger = logging.getLogger(__name__)

# Calibration curves are keyed by (signal, model); the mock reader gets its own
# namespace so no real model slug — and no OpenRouter env — is needed here.
_MOCK_MODEL_SLUG = "mock/reader"

# One reader round trip, slow enough that reusing a speculative read is
# unmistakably faster than starting one on the final transcript.
_READER_DELAY_S = 0.12

_TURN = "i skipped the gym again should i just cancel tomorrow too"
_TURN_INTERIM = "i skipped the gym again should i just cancel tomorrow"
_TURN_DIFFERENT = "actually forget the gym my sister called and it went badly"


class VerificationError(Exception):
    """Raised when an acceptance condition does not hold."""


@dataclass
class _Word:
    """Stand-in for one Deepgram word object."""

    word: str
    start: float
    end: float


@dataclass
class _Alternative:
    """Stand-in for one Deepgram transcript alternative."""

    words: list[_Word]


@dataclass
class _Channel:
    """Stand-in for the Deepgram channel wrapper."""

    alternatives: list[_Alternative]


@dataclass
class _Result:
    """Stand-in for a Deepgram streaming result payload."""

    channel: _Channel
    start: float


def _transcript_frame(text: str, *, words: list[tuple[str, float, float]] | None = None):
    """Build a final transcription frame, optionally with word timings.

    Args:
        text: Transcript text.
        words: ``(word, start, end)`` triples; ``None`` attaches no timings, as
            a provider that reports none would.

    Returns:
        The :class:`TranscriptionFrame`.

    Raises:
        TypeError: If ``words`` entries are malformed.
    """
    result = None
    if words is not None:
        result = _Result(
            channel=_Channel([_Alternative([_Word(w, start, end) for w, start, end in words])]),
            start=words[0][1] - 0.4 if words else 0.0,
        )
    return TranscriptionFrame(text, "user", "2026-07-30T00:00:00Z", None, result)


class MockReaderClient:
    """Canned-response reader client with a fixed, measurable latency."""

    def __init__(self, *, delay_s: float = _READER_DELAY_S) -> None:
        """Start with an empty call log.

        Args:
            delay_s: Simulated round-trip latency per call.

        Raises:
            TypeError: Never.
        """
        self.delay_s = delay_s
        self.stakes_calls = 0

    async def complete_structured(
        self, prompt: str, response_model: type[BaseModel], call_name: str
    ) -> BaseModel:
        """Return a canned structured reply after the simulated latency.

        Args:
            prompt: Rendered prompt (ignored).
            response_model: Expected reply schema.
            call_name: Reader call name.

        Returns:
            A valid instance of ``response_model``.

        Raises:
            VerificationError: If an unexpected schema is requested.
        """
        await asyncio.sleep(self.delay_s)
        if response_model is InterpretationSamples:
            return InterpretationSamples(
                interpretations=[
                    "He wants permission to skip tomorrow as well.",
                    "He is asking whether the streak still matters.",
                    "He is venting and wants the pattern named.",
                ]
            )
        if response_model is StakesLabel:
            self.stakes_calls += 1
            return StakesLabel(stakes="moderate")
        raise VerificationError(f"unexpected response model: {response_model}")


class FakeRepository:
    """In-memory stand-in for the slice of ``Repository`` the agent uses."""

    def __init__(self) -> None:
        """Initialize empty in-memory stores.

        Raises:
            MemoryError: Effectively never.
        """
        self.traces: dict[uuid.UUID, Trace] = {}
        self.signals: list[Signal] = []
        self._users: dict[uuid.UUID, User] = {}
        self._posteriors: dict[uuid.UUID, dict[str, ArmPosterior]] = {}

    async def add_user(self, user: User) -> None:
        """Store a user.

        Args:
            user: The user to store.

        Raises:
            KeyError: Effectively never.
        """
        self._users[user.id] = user

    async def get_posteriors(self, user_id: uuid.UUID) -> dict[str, ArmPosterior]:
        """Fetch stored posteriors.

        Args:
            user_id: The user's id.

        Returns:
            Mapping of arm name to posterior.

        Raises:
            KeyError: Effectively never.
        """
        return dict(self._posteriors.get(user_id, {}))

    async def upsert_posterior(self, user_id: uuid.UUID, arm: str, posterior: ArmPosterior) -> None:
        """Store one arm's posterior.

        Args:
            user_id: The user's id.
            arm: Arm name.
            posterior: The posterior to store.

        Raises:
            KeyError: Effectively never.
        """
        self._posteriors.setdefault(user_id, {})[arm] = posterior

    async def insert_trace(self, trace: Trace) -> None:
        """Store a trace row.

        Args:
            trace: The trace to store.

        Raises:
            KeyError: Effectively never.
        """
        self.traces[trace.id] = trace

    async def update_trace_response(self, trace_id: uuid.UUID, response: str) -> None:
        """Attach a response to a stored trace.

        Args:
            trace_id: The trace to update.
            response: The response text.

        Raises:
            KeyError: If the trace is absent.
        """
        self.traces[trace_id] = self.traces[trace_id].model_copy(update={"response": response})

    async def get_digest_facts(self, user_id: uuid.UUID) -> list:
        """Return no digest facts (this harness predates any derivation).

        Args:
            user_id: The user's id.

        Returns:
            An empty list.

        Raises:
            KeyError: Effectively never.
        """
        return []

    async def get_traits(self, user_id: uuid.UUID) -> list:
        """Return no traits.

        Args:
            user_id: The user's id.

        Returns:
            An empty list.

        Raises:
            KeyError: Effectively never.
        """
        return []

    async def get_latest_narrative(self, user_id: uuid.UUID) -> None:
        """Return no narrative.

        Args:
            user_id: The user's id.

        Returns:
            ``None``.

        Raises:
            KeyError: Effectively never.
        """
        return None

    async def add_signal(self, signal: Signal) -> None:
        """Store a behavioral signal.

        Args:
            signal: The signal to store.

        Raises:
            MemoryError: Effectively never.
        """
        self.signals.append(signal)

    def detectors(self) -> list[str]:
        """List the detectors that have written signals, in order.

        Returns:
            Detector names.

        Raises:
            TypeError: Never.
        """
        return [signal.detector for signal in self.signals]


@dataclass
class _Harness:
    """A live one-processor pipeline that can be driven from outside."""

    processor: FrameProcessor
    down: asyncio.Queue = field(default_factory=asyncio.Queue)
    up: asyncio.Queue = field(default_factory=asyncio.Queue)

    async def __aenter__(self) -> "_Harness":
        """Start the pipeline and wait for it to come up.

        Returns:
            This harness.

        Raises:
            asyncio.TimeoutError: If the pipeline does not start.
        """
        pipeline = Pipeline(
            [
                QueuedFrameProcessor(queue=self.up, queue_direction=FrameDirection.UPSTREAM),
                self.processor,
                QueuedFrameProcessor(queue=self.down, queue_direction=FrameDirection.DOWNSTREAM),
            ]
        )
        self._worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
        self._runner = WorkerRunner(handle_sigint=False)
        await self._runner.add_workers(self._worker)
        self._task = asyncio.create_task(self._runner.run())
        await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        """Stop the pipeline.

        Raises:
            asyncio.CancelledError: If shutdown is interrupted.
        """
        await self._worker.queue_frame(EndFrame())
        await self._task

    async def send(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        """Push a frame into the pipeline.

        Args:
            frame: The frame to send.
            direction: Direction to send it.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await self._worker.queue_frame(frame, direction)

    async def settle(self, seconds: float = 0.05) -> None:
        """Let the pipeline drain.

        Args:
            seconds: How long to wait.

        Raises:
            asyncio.CancelledError: If cancelled while waiting.
        """
        await asyncio.sleep(seconds)

    def drain(self) -> list[Frame]:
        """Collect and clear the downstream frames seen so far.

        Returns:
            The frames, in order.

        Raises:
            asyncio.QueueEmpty: Never; the queue is drained defensively.
        """
        frames: list[Frame] = []
        while not self.down.empty():
            frames.append(self.down.get_nowait())
        return frames

    async def wait_for(self, frame_type: type, wait_s: float = 2.0) -> Frame:
        """Wait until a frame of the given type comes out downstream.

        Args:
            frame_type: The type to wait for.
            wait_s: Seconds to wait.

        Returns:
            The matching frame.

        Raises:
            VerificationError: If the frame never arrives.
        """
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                frame = await asyncio.wait_for(self.down.get(), timeout=0.1)
            except TimeoutError:
                continue
            if isinstance(frame, frame_type):
                return frame
        raise VerificationError(f"never saw a {frame_type.__name__} downstream")


class RecordingNotifier:
    """Captures the turn states the gate publishes."""

    def __init__(self) -> None:
        """Start with an empty state log.

        Raises:
            MemoryError: Effectively never.
        """
        self.states: list[TurnState] = []
        self.moves: list[str | None] = []

    async def notify_state(self, state: TurnState, move: str | None = None) -> None:
        """Record a published state and the move it carried.

        Args:
            state: The state published.
            move: The move published with it, if any.

        Raises:
            MemoryError: Effectively never.
        """
        self.states.append(state)
        self.moves.append(move)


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


def check_stt_configuration() -> None:
    """Check the Deepgram service is configured to preserve disfluencies.

    Raises:
        VerificationError: If any transcript setting would hide measurement.
    """
    service = build_stt_service(
        settings=AgentSettings(),
        voice=type(
            "Keys",
            (),
            {
                "deepgram_api_key": type("S", (), {"get_secret_value": lambda self: "test"})(),
                "elevenlabs_api_key": None,
                "elevenlabs_voice_id": "",
                "daily_api_key": None,
            },
        )(),
    )
    kwargs = service._build_connect_kwargs()
    _check("filler_words reaches the Deepgram query", filler_words_query_param(service) == "true")
    _check("smart formatting is off", kwargs.get("smart_format") == "false")
    _check("profanity filter is off", kwargs.get("profanity_filter") == "false")
    _check("interim results are on", kwargs.get("interim_results") == "true")
    _check(
        "model supports filler words (nova general)",
        "nova" in kwargs.get("model", "") and "general" in kwargs.get("model", ""),
    )
    disabled = KairosDeepgramSTTService(api_key="test", filler_words=False)
    _check("the flag is honestly reported when off", filler_words_query_param(disabled) == "false")


def check_prosody() -> None:
    """Check word timings become prosody, and unmeasured slots stay absent.

    Raises:
        VerificationError: If a measurement or absence is wrong.
    """
    tracker = SessionTimingTracker()
    tracker.open_turn()
    tracker.observe_transcript(
        _transcript_frame(
            "um i skipped the gym again uh should i cancel",
            words=[
                ("um", 1.0, 1.2),
                ("i", 1.3, 1.4),
                ("skipped", 1.4, 1.8),
                ("the", 1.8, 1.9),
                ("gym", 1.9, 2.2),
                ("again", 2.2, 2.6),
                ("uh", 2.7, 2.9),
                ("should", 3.0, 3.3),
                ("i", 3.3, 3.4),
                ("cancel", 3.4, 3.9),
            ],
        )
    )
    tracker.close_turn()
    _check("disfluent turn has a nonzero filler count", tracker.filler_count() == 2)
    timings = tracker.prosody()
    _check("filler rate is measured", timings.filler_rate == 0.2)
    _check(
        "pause before answering is measured from the word timings",
        timings.pause_before_ms is not None and abs(timings.pause_before_ms - 400.0) < 1.0,
    )
    # 10 words spanning 2.9s of audio is 206.9 wpm.
    _check(
        "speech rate is measured from the word timings",
        timings.speech_rate_wpm is not None and abs(timings.speech_rate_wpm - 206.9) < 0.5,
    )
    _check(
        "no bot turn yet means no response latency, not a zero",
        timings.response_latency_ms is None,
    )
    _check("first turn has no session median yet", timings.session_latency_median_ms is None)
    _check("baselines need two samples", tracker.baselines() == {})

    tracker.commit(timings)
    clean = SessionTimingTracker()
    clean.open_turn()
    clean.observe_transcript(
        _transcript_frame("i skipped the gym", words=[("i", 1.0, 1.1), ("skipped", 1.1, 1.5)])
    )
    _check("a clean turn reports a zero filler rate", clean.prosody().filler_rate == 0.0)

    silent = SessionTimingTracker()
    silent.open_turn()
    silent.observe_transcript(_transcript_frame("no timings attached"))
    empty = silent.prosody()
    _check(
        "a provider with no word timings yields absent slots",
        empty.filler_rate is None and empty.pause_before_ms is None,
    )

    tracker.open_turn()
    tracker.observe_transcript(
        _transcript_frame("again", words=[("again", 5.0, 5.4), ("really", 5.5, 5.9)])
    )
    tracker.close_turn()
    tracker.commit(tracker.prosody())
    _check(
        "baselines appear once there are two samples",
        {"pause", "speech_rate", "filler_rate"} <= set(tracker.baselines()),
    )

    latency = SessionTimingTracker()
    latency.note_bot_stopped_speaking()
    time.sleep(0.02)
    latency.open_turn()
    measured = latency.prosody().response_latency_ms
    _check("response latency is measured from the bot falling silent", (measured or 0) >= 15.0)
    _check(
        "p95 first-audio reports the session's worst turns",
        _percentile_sane(),
    )


def _percentile_sane() -> bool:
    """Check the first-audio percentile over a known sample.

    Returns:
        ``True`` when the percentile lands on the expected sample.

    Raises:
        VerificationError: Never.
    """
    tracker = SessionTimingTracker()
    for value in (100.0, 200.0, 300.0, 400.0, 5000.0):
        tracker.close_turn()
        tracker._first_audio_ms.append(value)
    return tracker.first_audio_percentile() == 5000.0


async def check_turn_gate() -> None:
    """Check push-to-talk boundaries, barge-in, and delivery signals.

    Raises:
        VerificationError: If the gate misreports a turn.
    """
    repo = FakeRepository()
    user = User()
    await repo.add_user(user)
    trace = Trace(user_id=user.id, session_id=uuid.uuid4(), turn_index=0, transcript="x")
    await repo.insert_trace(trace)
    recorder = TurnRecorder(user_id=user.id, repo=repo)
    recorder.bind(trace.id)
    notifier = RecordingNotifier()
    timing = SessionTimingTracker()
    gate = TurnGate(timing=timing, events=recorder, notifier=notifier)

    async with _Harness(gate) as harness:
        await gate.press()
        await harness.settle()
        pressed = [type(frame) for frame in harness.drain()]
        _check(
            "press opens the turn with speech-start frames in order",
            pressed[:2] == [VADUserStartedSpeakingFrame, UserStartedSpeakingFrame],
        )
        await gate.press()
        await harness.settle()
        _check("a repeated press is ignored", harness.drain() == [])

        await gate.release()
        await harness.settle()
        released = [type(frame) for frame in harness.drain()]
        _check(
            "release closes the turn with speech-end frames in order",
            released[:2] == [VADUserStoppedSpeakingFrame, UserStoppedSpeakingFrame],
        )
        _check(
            "the client is told it is listening, then that we are deciding",
            notifier.states == [TurnState.LISTENING, TurnState.DECIDING],
        )

        await harness.send(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        harness.drain()
        _check(
            "first audio is timed and written as a signal",
            DETECTOR_FIRST_AUDIO in repo.detectors(),
        )
        _check("the client is told the bot is speaking", notifier.states[-1] == TurnState.SPEAKING)

        await gate.press()
        await harness.settle(0.1)
        _check(
            "pressing over the bot broadcasts an interruption",
            any(isinstance(frame, InterruptionFrame) for frame in harness.drain()),
        )
        barge_ins = [s for s in repo.signals if s.detector == DETECTOR_BARGE_IN]
        _check("the barge-in is written as a friction signal", len(barge_ins) == 1)
        _check(
            "the barge-in records how far into the response it came",
            (barge_ins[0].payload.get("ms_into_response") or 0) > 0,
        )
        await gate.release()
        await harness.send(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        _check(
            "an interrupted response is not counted as completed",
            DETECTOR_COMPLETED not in repo.detectors(),
        )

        await harness.send(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        await harness.send(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        _check(
            "a response heard out to the end is counted as completed",
            DETECTOR_COMPLETED in repo.detectors(),
        )


async def check_cutting_in() -> None:
    """Check cancelling a reply still on its way, and tentative turns over a reply.

    Raises:
        VerificationError: If the gate cuts a reply off at the wrong moment.
    """
    repo = FakeRepository()
    user = User()
    await repo.add_user(user)
    trace = Trace(user_id=user.id, session_id=uuid.uuid4(), turn_index=0, transcript="x")
    await repo.insert_trace(trace)
    recorder = TurnRecorder(user_id=user.id, repo=repo)
    recorder.bind(trace.id)
    notifier = RecordingNotifier()
    gate = TurnGate(
        timing=SessionTimingTracker(),
        events=recorder,
        notifier=notifier,
        reply_text=lambda: "The weather tomorrow looks sunny.",
    )

    def interrupted(frames: list[Frame]) -> bool:
        return any(isinstance(frame, InterruptionFrame) for frame in frames)

    async with _Harness(gate) as harness:
        await gate.press()
        await gate.release()
        await harness.settle()
        harness.drain()
        await gate.press()
        await harness.settle(0.1)
        _check("a press while the reply is being prepared cancels it", interrupted(harness.drain()))
        _check(
            "cancelling a reply that never spoke is not a barge-in",
            DETECTOR_BARGE_IN not in repo.detectors(),
        )
        await gate.release()
        await harness.send(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        harness.drain()

        await gate.press(wait_for_words=True)
        await harness.settle(0.1)
        opened = harness.drain()
        _check(
            "a turn opened over the reply is marked tentative",
            any(isinstance(f, TentativeTurnFrame) and f.opened for f in opened),
        )
        _check("the reply is not cut off by the sound alone", not interrupted(opened))
        _check(
            "a tentative turn is not reported as listening yet",
            notifier.states[-1] is not TurnState.LISTENING,
        )
        _check("silence does not confirm the turn", not await gate.hear_words(""))
        _check("the reply's own echo does not confirm it", not await gate.hear_words("the weather"))
        await gate.release()
        await harness.settle(0.1)
        closed = harness.drain()
        _check(
            "a tentative turn with no words closes as dropped",
            any(isinstance(f, TentativeTurnFrame) and not f.opened for f in closed),
        )
        _check("the reply carried on through it", not interrupted(closed))
        _check(
            "the client is told the reply is still speaking",
            notifier.states[-1] == TurnState.SPEAKING,
        )

        await gate.press(wait_for_words=True)
        await harness.settle()
        harness.drain()
        _check("real words confirm the turn", await gate.hear_words("wait, I meant Tuesday"))
        await harness.settle(0.1)
        _check("and cut the reply off", interrupted(harness.drain()))
        _check("the client is told its turn is real", notifier.states[-1] is TurnState.LISTENING)
        _check("that cut is written as a barge-in", DETECTOR_BARGE_IN in repo.detectors())
        _check("once confirmed, later words pass straight through", await gate.hear_words("the"))


async def check_reopened_turn() -> None:
    """Check that a turn reopened before it was answered joins the new one.

    Raises:
        VerificationError: If the two halves are answered separately.
    """
    user = User()
    repo = FakeRepository()
    await repo.add_user(user)
    processor = DecisionProcessor(
        user_id=user.id,
        session_id=uuid.uuid4(),
        repo=repo,
        timing=SessionTimingTracker(),
        recorder=TurnRecorder(user_id=user.id, repo=repo),
        settings=AgentSettings(TURN_STOP_AGGREGATION_MS=300),
        corpus=load_corpus(),
        reader_client=MockReaderClient(),
        model_slug=_MOCK_MODEL_SLUG,
    )
    async with _Harness(processor) as harness:
        await harness.send(UserStartedSpeakingFrame())
        await harness.send(_transcript_frame("can you check", words=[("can", 0.0, 0.3)]))
        await harness.send(UserStoppedSpeakingFrame())
        await harness.settle(0.05)
        await harness.send(UserStartedSpeakingFrame())
        await harness.send(_transcript_frame("the deploy logs", words=[("the", 0.0, 0.3)]))
        await harness.send(UserStoppedSpeakingFrame())
        await harness.wait_for(LLMUpdateSettingsFrame)
        await harness.settle(0.2)
        stops = [f for f in harness.drain() if isinstance(f, UserStoppedSpeakingFrame)]
        traces = list(repo.traces.values())
        _check("the reopened turn writes one tape row", len(traces) == 1)
        _check(
            "that row holds both halves",
            traces[0].transcript == "can you check the deploy logs",
        )
        _check("one stop reaches the aggregator", len(stops) == 1)


async def check_hold_silence() -> None:
    """Check the hold_silence move through the gate and the decision layer.

    Raises:
        VerificationError: If a hold speaks, loses words, or never answers.
    """
    constitution = load_corpus().constitution
    _check(
        "holding silence is not offered on push-to-talk",
        HOLD_SILENCE not in feasible_arms(GateContext(), constitution),
    )
    _check(
        "holding silence is offered where Kairos ends the turn",
        HOLD_SILENCE in feasible_arms(GateContext(can_hold_silence=True), constitution),
    )

    notifier = RecordingNotifier()
    gate = TurnGate(
        timing=SessionTimingTracker(),
        events=TurnRecorder(user_id=uuid.uuid4(), repo=FakeRepository()),
        notifier=notifier,
        settings=AgentSettings(HOLD_SILENCE_MAX_S=0.3),
    )
    async with _Harness(gate) as harness:
        await gate.press()
        await gate.release()
        await harness.settle()
        harness.drain()
        await harness.send(HoldSilenceFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        reopened = [type(frame) for frame in harness.drain()]
        _check("a hold reopens the turn", UserStartedSpeakingFrame in reopened)
        _check(
            "the client is told it is listening, holding silence",
            (notifier.states[-1], notifier.moves[-1]) == (TurnState.LISTENING, HOLD_SILENCE),
        )
        await harness.settle(0.4)
        _check(
            "a hold with nothing more said closes the turn to answer",
            UserStoppedSpeakingFrame in [type(frame) for frame in harness.drain()],
        )
        await harness.send(HoldSilenceFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.1)
        await gate.note_speech()
        await harness.settle(0.4)
        _check(
            "speaking during a hold keeps the turn open",
            gate.mic_open and UserStoppedSpeakingFrame not in [type(f) for f in harness.drain()],
        )

    user = User()
    repo = FakeRepository()
    await repo.add_user(user)
    processor = DecisionProcessor(
        user_id=user.id,
        session_id=uuid.uuid4(),
        repo=repo,
        timing=SessionTimingTracker(),
        recorder=TurnRecorder(user_id=user.id, repo=repo),
        settings=AgentSettings(TURN_STOP_AGGREGATION_MS=50),
        corpus=load_corpus(),
        reader_client=MockReaderClient(),
        model_slug=_MOCK_MODEL_SLUG,
        can_hold_silence=True,
    )
    real_resolve = processor._resolve
    holds_left = [2]

    async def resolve_holding(transcript: str, rephrase_rate: float) -> object:
        # The bandit's draw is random; this forces the move under test.
        decision = await real_resolve(transcript, rephrase_rate)
        if decision is None or not holds_left[0]:
            return decision
        holds_left[0] -= 1
        return decision.model_copy(update={"chosen_arm": HOLD_SILENCE})

    processor._resolve = resolve_holding

    def upstream(harness: _Harness) -> list[Frame]:
        frames: list[Frame] = []
        while not harness.up.empty():
            frames.append(harness.up.get_nowait())
        return frames

    async with _Harness(processor) as harness:
        await harness.send(UserStartedSpeakingFrame())
        await harness.send(_transcript_frame("so the thing with the launch is", words=None))
        await harness.send(UserStoppedSpeakingFrame())
        await harness.settle(0.4)
        held = harness.drain()
        _check(
            "a hold asks the model nothing",
            not any(isinstance(f, LLMUpdateSettingsFrame) for f in held),
        )
        _check(
            "a hold's stop never reaches the aggregator",
            not any(isinstance(f, UserStoppedSpeakingFrame) for f in held),
        )
        _check(
            "a hold tells the gate to reopen",
            any(isinstance(f, HoldSilenceFrame) for f in upstream(harness)),
        )

        await harness.send(UserStartedSpeakingFrame())
        await harness.send(_transcript_frame("that we might slip a week", words=None))
        await harness.send(UserStoppedSpeakingFrame())
        await harness.settle(0.4)
        upstream(harness)
        await harness.send(UserStartedSpeakingFrame())
        await harness.send(UserStoppedSpeakingFrame())
        await harness.wait_for(LLMUpdateSettingsFrame)
        await harness.settle(0.2)
        rows = sorted(repo.traces.values(), key=lambda trace: trace.turn_index)
        _check(
            "two holds and one answer write three rows",
            [r.chosen_arm == HOLD_SILENCE for r in rows] == [True, True, False],
        )
        _check(
            "the answered row holds the whole thought",
            rows[-1].transcript == "so the thing with the launch is that we might slip a week",
        )
        _check(
            "holding is not offered again on a silence that ran out",
            HOLD_SILENCE not in rows[-1].gated_arms,
        )
        outcomes = {signal.trace_id: signal.detector for signal in repo.signals}
        _check(
            "going on after the first hold is written for it",
            outcomes.get(rows[0].id) == DETECTOR_SILENCE_RESUMED,
        )
        _check(
            "the second hold running out is written for it",
            outcomes.get(rows[1].id) == DETECTOR_SILENCE_EXPIRED,
        )


async def check_silent_turn() -> None:
    """Check that a turn with nothing to transcribe releases the client.

    A press that yields no transcript never reaches the LLM, so nothing
    downstream would move the client off "deciding" on its own.

    Raises:
        VerificationError: If the client is left waiting on an answer that is
            never coming, or is released while one is still on its way.
    """
    repo = FakeRepository()
    user = User()
    await repo.add_user(user)
    notifier = RecordingNotifier()
    settings = AgentSettings(SILENT_TURN_TIMEOUT_MS=100)
    gate = TurnGate(
        timing=SessionTimingTracker(),
        events=TurnRecorder(user_id=user.id, repo=repo),
        notifier=notifier,
        settings=settings,
    )

    async with _Harness(gate) as harness:
        await gate.press()
        await gate.release()
        await harness.settle(0.05)
        _check(
            "a turn still being answered leaves the client deciding",
            notifier.states[-1] == TurnState.DECIDING,
        )
        await harness.settle(0.15)
        _check(
            "a turn with nothing to answer returns the client to idle",
            notifier.states[-1] == TurnState.IDLE,
        )

        notifier.states.clear()
        await gate.press()
        await gate.release()
        await harness.send(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await harness.settle(0.2)
        _check(
            "an answered turn is never wrongly reported as silent",
            notifier.states == [TurnState.LISTENING, TurnState.DECIDING, TurnState.SPEAKING],
        )


async def _run_turn(
    harness: _Harness, *, interim: str | None, final: str
) -> tuple[float, LLMUpdateSettingsFrame, list[Frame]]:
    """Drive one turn through the decision processor and time the settle.

    Args:
        harness: The live harness wrapping the processor.
        interim: Interim transcript to speculate on, or ``None`` to skip it.
        final: The final transcript.

    Returns:
        Tuple of (seconds from speech-end to prompt delta, the delta
        frame, all frames drained after it).

    Raises:
        VerificationError: If no system-instruction delta is produced.
    """
    await harness.send(UserStartedSpeakingFrame())
    if interim is not None:
        await harness.send(InterimTranscriptionFrame(interim, "user", "2026-07-30T00:00:00Z"))
        await harness.settle(0.15)
    harness.drain()
    await harness.send(_transcript_frame(final, words=[("word", 1.0, 1.4), ("two", 1.4, 1.8)]))
    started = time.monotonic()
    await harness.send(UserStoppedSpeakingFrame())
    delta = await harness.wait_for(LLMUpdateSettingsFrame)
    elapsed = time.monotonic() - started
    await harness.settle(0.1)
    return elapsed, delta, harness.drain()


async def check_decision_wiring() -> None:
    """Check speculation, reuse, re-fire, prompt delivery, and the tape.

    Raises:
        VerificationError: If the decision does not reach the model correctly.
    """
    corpus = load_corpus()
    user = User()

    # Aggregation window is what debounces multiple finals into one settle; keep
    # it short so this script stays a unit check rather than a wait.
    settings = AgentSettings(TURN_STOP_AGGREGATION_MS=50)
    repo = FakeRepository()
    await repo.add_user(user)
    client = MockReaderClient()
    session_id = uuid.uuid4()
    processor = DecisionProcessor(
        user_id=user.id,
        session_id=session_id,
        repo=repo,
        timing=SessionTimingTracker(),
        recorder=TurnRecorder(user_id=user.id, repo=repo),
        settings=settings,
        corpus=corpus,
        reader_client=client,
        model_slug=_MOCK_MODEL_SLUG,
    )

    async with _Harness(processor) as harness:
        reuse_s, delta, rest = await _run_turn(harness, interim=_TURN_INTERIM, final=_TURN)
        _check("the speculative read is reused, not repeated", client.stakes_calls == 1)
        _check(
            "the stop frame is held until after the playbook delta",
            any(isinstance(frame, UserStoppedSpeakingFrame) for frame in rest),
        )
        prompt = delta.delta.system_instruction
        _check("the delta carries a system instruction", isinstance(prompt, str) and bool(prompt))
        _check("the prompt carries the constitution", "constitution" in prompt.lower())
        _check(
            "the prompt names no move to the model in the clear",
            "Never name the move" in prompt,
        )
        traces = list(repo.traces.values())
        _check("one trace row was written for the turn", len(traces) == 1)
        _check("the trace records the final transcript", traces[0].transcript == _TURN)
        _check("the trace records the chosen arm", bool(traces[0].chosen_arm))
        _check(
            "the trace records which curve calibrated each signal",
            bool(traces[0].calibration_versions),
        )

        cold_s, _, _ = await _run_turn(harness, interim=None, final=_TURN_DIFFERENT)
        _check("a turn with no speculation still decides", client.stakes_calls == 2)
        _check(
            f"reuse beats a cold read ({reuse_s * 1000:.0f}ms vs {cold_s * 1000:.0f}ms)",
            reuse_s < cold_s / 2,
        )

        before = client.stakes_calls
        await harness.send(UserStartedSpeakingFrame())
        await harness.send(InterimTranscriptionFrame(_TURN_INTERIM, "user", "2026-07-30T00:00:00Z"))
        await harness.settle(0.15)
        await harness.send(
            _transcript_frame(_TURN_DIFFERENT, words=[("word", 1.0, 1.4), ("two", 1.4, 1.8)])
        )
        await harness.send(UserStoppedSpeakingFrame())
        await harness.wait_for(LLMUpdateSettingsFrame)
        await harness.settle(0.1)
        _check(
            "a materially different final transcript re-fires the readers",
            client.stakes_calls == before + 2,
        )

        # Two finals for one utterance must become one tape row, not two.
        before_traces = len(repo.traces)
        await harness.send(UserStartedSpeakingFrame())
        await harness.send(_transcript_frame("first half", words=[("first", 1.0, 1.2)]))
        await harness.send(_transcript_frame("second half", words=[("second", 1.3, 1.5)]))
        await harness.send(UserStoppedSpeakingFrame())
        await harness.wait_for(LLMUpdateSettingsFrame)
        await harness.settle(0.1)
        joined = list(repo.traces.values())[-1]
        _check(
            "multiple finals for one utterance write one tape row",
            len(repo.traces) == before_traces + 1,
        )
        _check(
            "the joined transcript keeps both finals",
            joined.transcript == "first half second half",
        )

    repeat = FakeRepository()
    await repeat.add_user(user)
    rephrase_processor = DecisionProcessor(
        user_id=user.id,
        session_id=uuid.uuid4(),
        repo=repeat,
        timing=SessionTimingTracker(),
        recorder=TurnRecorder(user_id=user.id, repo=repeat),
        settings=settings,
        corpus=corpus,
        reader_client=MockReaderClient(delay_s=0.0),
        model_slug=_MOCK_MODEL_SLUG,
    )
    async with _Harness(rephrase_processor) as harness:
        await _run_turn(harness, interim=None, final=_TURN)
        await _run_turn(harness, interim=None, final=_TURN + " really")
        _check(
            "restating the previous turn is logged as a rephrase",
            DETECTOR_REPHRASE in repeat.detectors(),
        )


async def main() -> int:
    """Run every N8/N9 acceptance check.

    Returns:
        Process exit code: 0 on success, 1 on the first failed check.

    Raises:
        VerificationError: Propagated after logging when a check fails.
    """
    setup_logging()
    try:
        check_stt_configuration()
        check_prosody()
        await check_turn_gate()
        await check_cutting_in()
        await check_reopened_turn()
        await check_hold_silence()
        await check_silent_turn()
        await check_decision_wiring()
    except VerificationError:
        logger.exception("N8/N9 verification failed")
        return 1
    logger.info("all N8/N9 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
