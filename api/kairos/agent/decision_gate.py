"""Gate LLM context on Kairos decisions and manage deliberate silence."""

import asyncio
import logging
import time
from functools import lru_cache
from pathlib import Path

from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMUpdateSettingsFrame,
    MetricsFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.metrics.metrics import TurnMetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

from kairos.agent.acoustic import AcousticTracker
from kairos.agent.decision_processor import DecisionProcessor
from kairos.agent.settings import AgentSettings
from kairos.agent.signals import TurnRecorder
from kairos.agent.turn_gate import HoldingSilenceFrame

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0
_SILENCE_LINES = Path(__file__).parents[2] / "sensei" / "silence_lines"


@lru_cache
def _silence_line(arm: str) -> str:
    """Load a versioned deterministic silence utterance.

    Args:
        arm: ``give_space`` or ``prompt_gently``.

    Returns:
        The line to synthesize.

    Raises:
        ValueError: If the arm has no deterministic utterance.
        OSError: If its versioned file cannot be read.
    """
    if arm not in {"give_space", "prompt_gently"}:
        raise ValueError(f"no silence utterance for arm {arm!r}")
    return (_SILENCE_LINES / f"{arm}.txt").read_text(encoding="utf-8").strip()


class SmartTurnDecisionGate(FrameProcessor):
    """Hold context until policy settles and run silence checkpoints."""

    def __init__(
        self,
        *,
        decision: DecisionProcessor,
        acoustic: AcousticTracker,
        recorder: TurnRecorder,
        stop_strategy: TurnAnalyzerUserTurnStopStrategy,
        settings: AgentSettings,
        **kwargs,
    ) -> None:
        """Create the smart-turn gate.

        Args:
            decision: Upstream transcript reader and decision coordinator.
            acoustic: Shared acoustic tracker.
            recorder: Signal sink for silence outcomes.
            stop_strategy: Strategy to force at Kairos's silence ceiling.
            settings: Validated timer and speculation settings.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If collaborators are incompatible.
        """
        super().__init__(**kwargs)
        self._decision = decision
        self._acoustic = acoustic
        self._recorder = recorder
        self._stop_strategy = stop_strategy
        self._settings = settings
        self._silence_task: asyncio.Task | None = None
        self._silence_started_at: float | None = None
        self._checkpoint_count = 0
        self._boundary_source = "model"
        self._boundary_silence_ms = 0.0
        self._boundary_confidence: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Observe turn metrics, gate context, and forward all other frames.

        Args:
            frame: Pipeline frame.
            direction: Frame direction.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, MetricsFrame):
            await self._observe_turn_metrics(frame)
        elif isinstance(frame, VADUserStartedSpeakingFrame | UserStartedSpeakingFrame):
            await self._on_speech_resumed()
        elif isinstance(frame, LLMContextFrame) and direction is FrameDirection.DOWNSTREAM:
            await self._stop_silence_loop()
            decision = await self._decision.prepare_context()
            if decision is not None:
                await self._recorder.on_endpoint_decision(
                    source=self._boundary_source,
                    silence_ms=self._boundary_silence_ms,
                    completion_confidence=self._boundary_confidence,
                )
                await self.push_frame(
                    LLMUpdateSettingsFrame(
                        delta=LLMSettings(system_instruction=decision.system_prompt)
                    ),
                    FrameDirection.DOWNSTREAM,
                )
            await self.push_frame(frame, direction)
            return
        await self.push_frame(frame, direction)

    async def _observe_turn_metrics(self, frame: MetricsFrame) -> None:
        """Record Smart Turn probabilities and react to incomplete pauses.

        Args:
            frame: Metrics frame emitted by the stop strategy.

        Raises:
            asyncio.CancelledError: If refreshing speculation is cancelled.
        """
        for metric in frame.data:
            if not isinstance(metric, TurnMetricsData):
                continue
            self._acoustic.observe_turn_prediction(
                probability=metric.probability,
                is_complete=metric.is_complete,
            )
            self._boundary_confidence = metric.probability
            if metric.is_complete:
                self._boundary_source = "model"
                self._boundary_silence_ms = self._elapsed_silence_ms()
                await self._stop_silence_loop()
            else:
                await self._decision.refresh_speculation()
                self._start_silence_loop()

    def _start_silence_loop(self) -> None:
        """Start checkpoints after an incomplete prediction if not already active.

        Raises:
            RuntimeError: If the processor task manager is unavailable.
        """
        if self._silence_task is not None:
            return
        self._silence_started_at = time.monotonic()
        self._checkpoint_count = 0
        self._silence_task = self.create_task(self._run_silence_loop(), "silence_checkpoints")

    async def _run_silence_loop(self) -> None:
        """Draw silence arms on a backoff schedule until speech or the ceiling.

        Raises:
            asyncio.CancelledError: When speech resumes or the turn completes.
        """
        delay_ms = float(self._settings.silence_first_checkpoint_ms)
        try:
            while self._checkpoint_count < self._settings.silence_max_checkpoints:
                remaining_ms = self._settings.silence_max_ms - self._elapsed_silence_ms()
                if remaining_ms <= 0:
                    break
                await asyncio.sleep(min(delay_ms, remaining_ms) / _MS_PER_S)
                if self._elapsed_silence_ms() >= self._settings.silence_max_ms:
                    break
                decision = await self._decision.decide_silence_checkpoint()
                self._checkpoint_count += 1
                arm = "hold_silence" if decision is None else decision.chosen_arm
                await self.push_frame(
                    HoldingSilenceFrame(
                        checkpoint=self._checkpoint_count,
                        spoken=arm != "hold_silence",
                    ),
                    FrameDirection.UPSTREAM,
                )
                if arm != "hold_silence":
                    line = _silence_line(arm)
                    await self._recorder.attach_response(line)
                    await self.push_frame(TTSSpeakFrame(line))
                delay_ms *= self._settings.silence_checkpoint_backoff

            remaining_ms = self._settings.silence_max_ms - self._elapsed_silence_ms()
            if remaining_ms > 0:
                await asyncio.sleep(remaining_ms / _MS_PER_S)
            await self._recorder.on_silence_abandoned(
                held_ms=self._elapsed_silence_ms(),
                checkpoint_count=self._checkpoint_count,
            )
            self._boundary_source = "ceiling"
            self._boundary_silence_ms = self._elapsed_silence_ms()
            # Context gating during trigger_user_turn_stopped must not cancel
            # the task that is still finalizing the controller's turn.
            self._silence_task = None
            await self._stop_strategy.trigger_user_turn_stopped()
        except asyncio.CancelledError:
            raise
        finally:
            self._silence_task = None

    async def _on_speech_resumed(self) -> None:
        """Stop deliberate silence and record that the user continued.

        Raises:
            asyncio.CancelledError: If task cancellation is interrupted.
        """
        if self._silence_started_at is not None and self._checkpoint_count:
            await self._recorder.on_silence_resumed(
                held_ms=self._elapsed_silence_ms(),
                checkpoint_count=self._checkpoint_count,
            )
        await self._stop_silence_loop()

    def _elapsed_silence_ms(self) -> float:
        """Return elapsed time in the active silence.

        Returns:
            Elapsed milliseconds, or zero when no silence is active.

        Raises:
            OSError: If the monotonic clock is unavailable.
        """
        if self._silence_started_at is None:
            return 0.0
        return (time.monotonic() - self._silence_started_at) * _MS_PER_S

    async def _stop_silence_loop(self) -> None:
        """Cancel and clear the active silence loop.

        Raises:
            asyncio.CancelledError: If teardown is cancelled.
        """
        task = self._silence_task
        self._silence_task = None
        self._silence_started_at = None
        self._checkpoint_count = 0
        if task is not None and task is not asyncio.current_task():
            await self.cancel_task(task)

    async def cleanup(self) -> None:
        """Cancel silence work before processor teardown.

        Raises:
            asyncio.CancelledError: If teardown is cancelled.
        """
        await self._stop_silence_loop()
        await super().cleanup()
