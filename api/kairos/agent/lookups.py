"""Lookups on the speech path: acknowledging, waiting, and reporting (plan 003, G1).

A lookup reaches a reply in one of three ways, by how long it takes:

- Up front: a tool that can tell from the words alone what to read starts at
  the same moment as the readers, and what it found is in the turn's
  instruction before the model runs.
- Quick: the model calls the tool, an acknowledgment is spoken, and the reply
  waits for the result.
- Slow: the model calls the tool, an acknowledgment is spoken, and the
  conversation carries on. When the result lands it gets a decision of its
  own (``async_result``): a neutral reporting instruction and a trace row,
  with no move drawn. If the person is speaking when it lands, it is given in
  the reply to what they say instead.

Every log line here is tagged ``[lookup]``.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMUpdateSettingsFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings

from kairos.agent.errors import ToolFailedError, ToolRegistrationError
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.settings import AgentSettings, agent_settings
from kairos.agent.signals import TurnRecorder
from kairos.agent.tools import ToolSpeed, VoiceTool
from kairos.decision.orchestrator import AsyncResultRequest, decide_async_result
from kairos.repository import Repository, RepositoryError
from kairos.sensei import SenseiCorpus

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0
# Pipecat runs no inference on an empty result, so an empty lookup is said in words.
_EMPTY_RESULT = "The lookup came back empty."


class _QuickState(StrEnum):
    """Where a quick lookup's answer stands."""

    RUNNING = "running"
    DELIVERED = "delivered"
    ANSWERING = "answering"


@dataclass(frozen=True)
class LandedResult:
    """A slow lookup whose result is in the conversation but not yet spoken."""

    tool_call_id: str
    tool_name: str
    origin_turn: int
    lookup_ms: float


@dataclass(frozen=True)
class Prefetched:
    """What the up-front lookups found for one turn."""

    texts: dict[str, str]
    elapsed_ms: float


@dataclass(frozen=True)
class Report:
    """The decision for a landed result: what to install and which row to write on."""

    instruction: str
    trace_id: uuid.UUID | None


class LookupCoordinator:
    """Session state for lookups: what is running, what landed, what was said.

    One instance per session, shared by the tool handlers, the decision
    processor, the turn gate, and the watcher that sits after the model.
    """

    def __init__(
        self,
        *,
        tools: Sequence[VoiceTool],
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        repo: Repository,
        recorder: TurnRecorder,
        timing: SessionTimingTracker,
        settings: AgentSettings | None = None,
        corpus: SenseiCorpus | None = None,
    ) -> None:
        """Create the coordinator for one session.

        Args:
            tools: The read-only tools offered to the model this session.
            user_id: Whose tape lookup reports are written to.
            session_id: Conversation the lookups belong to.
            repo: Repository for ``async_result`` trace rows.
            recorder: Writer that is pointed at a report's row while it is spoken.
            timing: Session timing tracker, told when speech is not a turn's answer.
            settings: Agent settings; loaded from the environment when omitted.
            corpus: Sensei corpus override for the reporting prompt.

        Raises:
            ToolRegistrationError: If two tools share a name.
            kairos.config.ConfigError: If agent settings fail validation.
        """
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names):
            raise ToolRegistrationError(f"tool names must be unique: {sorted(names)}")
        self._tools: dict[str, VoiceTool] = {tool.name: tool for tool in tools}
        self._user_id = user_id
        self._session_id = session_id
        self._repo = repo
        self._recorder = recorder
        self._timing = timing
        self._settings = settings or agent_settings()
        self._corpus = corpus
        self._quick: dict[str, _QuickState] = {}
        self._landed: list[LandedResult] = []
        self._turn_index = 0
        self._turn_instruction: str | None = None
        # One quick acknowledgment per turn: a turn that chains lookups said "one sec" for each.
        self._acked_turn: int | None = None

    @property
    def turn_instruction(self) -> str | None:
        """The instruction the last decided turn installed, if any turn was decided."""
        return self._turn_instruction

    def tools_schema(self) -> ToolsSchema:
        """Describe the session's tools to the model.

        Returns:
            The schema to build the conversation context with.

        Raises:
            AttributeError: If a tool left a required attribute unset.
        """
        return ToolsSchema(standard_tools=[tool.schema() for tool in self._tools.values()])

    def register(self, llm: LLMService) -> None:
        """Register a handler for every tool on the model service.

        Args:
            llm: The service whose function calls these tools answer.

        Raises:
            ValueError: If a tool uses a name pipecat reserves.
        """
        for tool in self._tools.values():
            # A slow tool must outlive an interruption: that is what makes it asynchronous.
            llm.register_function(
                tool.name, self._handle, cancel_on_interruption=tool.speed is ToolSpeed.QUICK
            )
        logger.info(
            "[lookup] tools on offer: %s",
            ", ".join(f"{tool.name} ({tool.speed})" for tool in self._tools.values()),
        )

    def answer_pending(self) -> bool:
        """Say whether a quick lookup's answer is still on its way.

        The turn gate asks this when speech stops, so an acknowledgment ending
        is not mistaken for the end of the reply.

        Returns:
            ``True`` while any quick lookup has not been answered yet.

        Raises:
            AttributeError: Never; the state always exists.
        """
        return bool(self._quick)

    def note_turn(self, turn_index: int, instruction: str | None) -> None:
        """Remember the turn now being answered.

        Args:
            turn_index: Index of the turn that just settled.
            instruction: The instruction it installed, or ``None`` if the
                decision failed and the previous one stays in force.

        Raises:
            TypeError: If ``turn_index`` is not an integer.
        """
        self._turn_index = turn_index
        if instruction is not None:
            self._turn_instruction = instruction

    def take_landed(self) -> list[LandedResult]:
        """Hand over the results that have landed and not been spoken, and forget them.

        Returns:
            The landed results, oldest first; empty when none are waiting.

        Raises:
            AttributeError: Never; the state always exists.
        """
        landed, self._landed = self._landed, []
        return landed

    def on_response_start(self) -> None:
        """Note that the model began a reply, which answers any delivered quick lookup.

        Raises:
            AttributeError: Never; the state always exists.
        """
        self._quick = {
            call: _QuickState.ANSWERING if state is _QuickState.DELIVERED else state
            for call, state in self._quick.items()
        }

    def on_response_end(self) -> None:
        """Note that the model finished a reply; lookups it answered are done.

        Raises:
            AttributeError: Never; the state always exists.
        """
        self._quick = {
            call: state for call, state in self._quick.items() if state is not _QuickState.ANSWERING
        }

    async def prefetch(self, transcript: str) -> Prefetched:
        """Run every tool's up-front read at once, inside one budget.

        Started at the same moment as the readers. A tool that fails or
        overruns is left out of the turn; this never raises for it.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            What was found, by tool name, and how long the reads took together.

        Raises:
            asyncio.CancelledError: If the turn is abandoned.
        """
        started = time.perf_counter()
        tools = list(self._tools.values())
        found = await asyncio.gather(*(self._prefetch_one(tool, transcript) for tool in tools))
        elapsed_ms = (time.perf_counter() - started) * _MS_PER_S
        texts = {tool.name: text for tool, text in zip(tools, found, strict=True) if text}
        if texts:
            logger.info("[lookup] read up front: %s in %.0fms", sorted(texts), elapsed_ms)
        return Prefetched(texts=texts, elapsed_ms=elapsed_ms)

    async def _prefetch_one(self, tool: VoiceTool, transcript: str) -> str | None:
        """Run one tool's up-front read under the budget.

        Args:
            tool: The tool to ask.
            transcript: What the person has said so far this turn.

        Returns:
            The text it found, or ``None`` if it declined, failed, or overran.

        Raises:
            asyncio.CancelledError: If the turn is abandoned.
        """
        budget_s = self._settings.tool_prefetch_timeout_ms / _MS_PER_S
        try:
            text = await asyncio.wait_for(tool.prefetch(transcript), budget_s)
        except TimeoutError:
            logger.exception(
                "[lookup] up-front read %s overran %.1fs; left out", tool.name, budget_s
            )
            return None
        except Exception:
            logger.exception("[lookup] up-front read %s failed; left out", tool.name)
            return None
        return text.strip() if text and text.strip() else None

    async def _acknowledge(self, llm: LLMService, tool: VoiceTool) -> None:
        """Say that a lookup has started, so the wait is not silence.

        A quick lookup is acknowledged once per turn; the lookups the model
        chains after it in the same turn start silently.

        Args:
            llm: The model service; the line is spoken from its place in the pipeline.
            tool: The tool being called.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        quick = tool.speed is ToolSpeed.QUICK
        line = (self._settings.tool_ack_quick if quick else self._settings.tool_ack_slow).strip()
        if not line or (quick and self._acked_turn == self._turn_index):
            return
        if quick:
            self._acked_turn = self._turn_index
        # Kept out of the context for a quick call: its result must be the newest
        # message when the reply is generated, not a line Kairos said.
        await llm.push_frame(TTSSpeakFrame(line, append_to_context=not quick))

    async def _run(self, tool: VoiceTool, arguments: Mapping[str, Any]) -> tuple[str, str]:
        """Run a tool to a result that can always be spoken from.

        A failure is turned into words instead of raised, so Kairos reports it
        honestly and the conversation is never left waiting.

        Args:
            tool: The tool to run.
            arguments: The arguments the model supplied.

        Returns:
            The result text and an outcome label for the log.

        Raises:
            asyncio.CancelledError: If the call is interrupted or the session ends.
        """
        quick = tool.speed is ToolSpeed.QUICK
        timeout_s = (
            self._settings.tool_quick_timeout_s if quick else self._settings.tool_slow_timeout_s
        )
        try:
            result = await asyncio.wait_for(tool.run(arguments), timeout_s)
        except TimeoutError:
            logger.exception("[lookup] %s did not finish within %.0fs", tool.name, timeout_s)
            message = f"The {tool.name} lookup did not finish within {timeout_s:.0f} seconds."
            return message, "timeout"
        except ToolFailedError as exc:
            logger.exception("[lookup] %s could not answer", tool.name)
            return f"The {tool.name} lookup failed: {exc}", "failed"
        except Exception:
            logger.exception("[lookup] %s raised an unexpected error", tool.name)
            return f"The {tool.name} lookup failed.", "failed"
        return (result.strip(), "ok") if result and result.strip() else (_EMPTY_RESULT, "empty")

    async def _handle(self, params: FunctionCallParams) -> None:
        """Answer one function call from the model.

        Args:
            params: Pipecat's function-call parameters.

        Raises:
            asyncio.CancelledError: If the call is interrupted or the session ends.
            Exception: If the acknowledgment cannot be queued; logged first.
        """
        tool = self._tools[params.function_name]
        call = params.tool_call_id
        quick = tool.speed is ToolSpeed.QUICK
        origin_turn = self._turn_index
        logger.info(
            "[lookup] %s started call=%s speed=%s turn=%d", tool.name, call, tool.speed, origin_turn
        )
        if quick:
            self._quick[call] = _QuickState.RUNNING
        started = time.perf_counter()
        try:
            await self._acknowledge(params.llm, tool)
            result, outcome = await self._run(tool, params.arguments)
        except asyncio.CancelledError:
            self._quick.pop(call, None)
            logger.info("[lookup] %s cancelled call=%s", tool.name, call)
            raise
        except Exception:
            self._quick.pop(call, None)
            logger.exception("[lookup] %s could not be started call=%s", tool.name, call)
            raise
        lookup_ms = (time.perf_counter() - started) * _MS_PER_S
        logger.info(
            "[lookup] %s finished call=%s outcome=%s in %.0fms", tool.name, call, outcome, lookup_ms
        )
        if quick:
            self._quick[call] = _QuickState.DELIVERED
        else:
            # Recorded before the result is handed back, so whichever reply
            # carries it (a report, or the next turn) finds it waiting.
            self._landed.append(
                LandedResult(
                    tool_call_id=call,
                    tool_name=tool.name,
                    origin_turn=origin_turn,
                    lookup_ms=lookup_ms,
                )
            )
        await params.result_callback(result)

    async def report(self, landed: Sequence[LandedResult]) -> Report | None:
        """Decide how landed results are voiced, and write the decision's trace row.

        Args:
            landed: The results about to be spoken, oldest first.

        Returns:
            The reporting instruction and the row it was written on, or
            ``None`` if the instruction could not be compiled (the report then
            runs on whatever instruction is in force).

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        request = AsyncResultRequest(
            user_id=self._user_id,
            session_id=self._session_id,
            turn_index=landed[-1].origin_turn,
            lookup_ms=max(item.lookup_ms for item in landed),
        )
        try:
            decision = await decide_async_result(request, loaded_corpus=self._corpus)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[lookup] reporting instruction failed to compile")
            return None
        # A report is not the answer to a turn, so its audio is not a first-audio sample.
        self._timing.skip_first_audio()
        try:
            await self._repo.insert_trace(decision.to_trace())
        except RepositoryError:
            logger.exception(
                "[lookup] could not write trace %s; this report will not be on the tape",
                decision.trace_id,
            )
            return Report(instruction=decision.system_prompt, trace_id=None)
        logger.info(
            "[lookup] reporting %s as its own decision: trace=%s",
            ", ".join(f"{item.tool_name}:{item.tool_call_id}" for item in landed),
            decision.trace_id,
        )
        return Report(instruction=decision.system_prompt, trace_id=decision.trace_id)

    def bind_report(self, report: Report) -> None:
        """Point the session's signal and response writes at a report's row.

        Args:
            report: The report about to be spoken.

        Raises:
            TypeError: If the report's trace id is not a UUID.
        """
        if report.trace_id is None:
            # No row to write on: better no signals than signals on an earlier turn.
            self._recorder.release()
        else:
            self._recorder.bind(report.trace_id)


class LookupWatcher(FrameProcessor):
    """Catches the inference a landed result triggers, and decides it first.

    Sits after the model and the response recorder. A result's context frame
    travels upstream through here on its way to the model, so the reporting
    instruction can be installed immediately ahead of it; installing it any
    earlier would leave it in force for whatever else is said in between.
    """

    def __init__(self, *, lookups: LookupCoordinator, **kwargs) -> None:
        """Create the watcher.

        Args:
            lookups: The session's lookup coordinator.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If ``lookups`` is not a :class:`LookupCoordinator`.
        """
        super().__init__(**kwargs)
        self._lookups = lookups
        self._generating = False
        self._reporting = False
        self._report_after_response: Report | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Decide result-triggered inferences and track the model's replies.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame) and direction is FrameDirection.UPSTREAM:
            await self._on_result_inference()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._generating = True
            self._lookups.on_response_start()
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._generating = False
            self._lookups.on_response_end()
            await self._on_response_end()

        await self.push_frame(frame, direction)

    async def _install(self, instruction: str) -> None:
        """Send a system instruction to the model, ahead of whatever follows.

        Args:
            instruction: The instruction to put in force.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await self.push_frame(
            LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=instruction)),
            FrameDirection.UPSTREAM,
        )

    async def _on_result_inference(self) -> None:
        """Give a landed result its own decision before the model runs on it.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        landed = self._lookups.take_landed()
        if not landed:
            # A quick lookup's answer: it belongs to the turn, whose instruction stands.
            logger.debug("[lookup] follow-up inference with no landed result; nothing to decide")
            return
        report = await self._lookups.report(landed)
        if report is None:
            return
        await self._install(report.instruction)
        if self._generating:
            # The reply in flight must finish on its own row before this one is bound.
            self._report_after_response = report
        else:
            self._lookups.bind_report(report)
            self._reporting = True

    async def _on_response_end(self) -> None:
        """Bind a waiting report, or put the turn's instruction back after one.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if self._report_after_response is not None:
            self._lookups.bind_report(self._report_after_response)
            self._report_after_response = None
            self._reporting = True
            return
        if not self._reporting:
            return
        self._reporting = False
        instruction = self._lookups.turn_instruction
        if instruction is not None:
            # The report is generated; nothing later should run on its instruction.
            await self._install(instruction)
            logger.info("[lookup] report generated; the turn's instruction is back in force")
