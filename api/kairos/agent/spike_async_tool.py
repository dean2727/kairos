"""Spike, not a feature: how a late asynchronous tool result meets the decision layer.

Plan 003, section 3.2. Behind ``SPIKE_ASYNC_TOOL`` (off by default) the session
gets one fake tool registered with ``cancel_on_interruption=False``: it sleeps,
then returns a fixed string. The LLM service is swapped for a subclass that only
logs, so a session log shows, in order, every system instruction installed, when
Kairos starts and stops speaking, when the result lands, and which instruction
was active at each inference. Every line is tagged ``[spike-async]``.
"""

import asyncio
import hashlib
import logging
from pathlib import Path

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    LLMContextFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.services.settings import LLMSettings

from kairos.agent.settings import AgentSettings

logger = logging.getLogger(__name__)

TOOL_NAME = "slow_lookup"
# Fixed and recognizable, so you can hear when Kairos is reporting it.
TOOL_RESULT = "Lookup finished: the blue build is green, forty-two tests passed."

_REPORT_PROMPT_PATH = Path(__file__).parent / "prompts" / "spike_async_report.md"
_HEAD_CHARS = 80

_TOOL_SCHEMA = FunctionSchema(
    name=TOOL_NAME,
    description=(
        "Start a slow background lookup. Call this whenever the user asks you to run "
        "the slow lookup or the test lookup. It runs in the background and its result "
        "arrives later as a separate message; do not wait for it or guess the result."
    ),
    properties={"query": {"type": "string", "description": "What to look up."}},
    required=["query"],
)


class SpikeAsyncToolError(Exception):
    """Base error for the async-tool spike."""


class SpikePromptError(SpikeAsyncToolError):
    """Raised when the reporting prompt file cannot be read."""


def _fingerprint(text: str | None) -> str:
    """Summarize an instruction so log lines can be matched by eye.

    Args:
        text: The system instruction, or ``None`` when none is set.

    Returns:
        ``sha=<8 hex> head=<first characters>``, or ``<none>``.

    Raises:
        UnicodeEncodeError: Never in practice; instructions are UTF-8 text.
    """
    if not text:
        return "<none>"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    head = " ".join(text.split())[:_HEAD_CHARS]
    return f"sha={digest} head={head!r}"


def _trigger(context: LLMContext) -> str:
    """Name what caused this inference, from the newest message in the context.

    Args:
        context: The context the LLM is about to run on.

    Returns:
        ``async_result:<kind>`` when an async-tool message is newest, otherwise
        the newest message's role (``user`` for an ordinary turn).

    Raises:
        TypeError: If a message is not a mapping.
    """
    messages = context.get_messages()
    if not messages:
        return "empty"
    newest = messages[-1]
    if not isinstance(newest, dict):
        return type(newest).__name__
    payload = async_tool_messages.parse_message(newest)
    if payload is not None:
        return f"async_result:{payload.kind}"
    return str(newest.get("role"))


class SpikeLoggingLLMService(OpenRouterLLMService):
    """OpenRouter service that logs instruction installs and inferences, nothing more."""

    def __init__(self, **kwargs) -> None:
        """Create the service.

        Args:
            **kwargs: Forwarded to :class:`OpenRouterLLMService`.

        Raises:
            TypeError: If an argument is not accepted by the parent.
        """
        super().__init__(**kwargs)
        self._installs = 0
        self._inferences = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Log the frames that answer the spike's questions, then defer to the parent.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.

        Raises:
            Exception: Whatever the parent service raises.
        """
        if isinstance(frame, LLMUpdateSettingsFrame) and frame.delta is not None:
            instruction = frame.delta.system_instruction
            if isinstance(instruction, str):
                self._installs += 1
                logger.info(
                    "[spike-async] instruction install #%d %s",
                    self._installs,
                    _fingerprint(instruction),
                )
        elif isinstance(frame, BotStartedSpeakingFrame):
            logger.info("[spike-async] bot started speaking")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            logger.info("[spike-async] bot stopped speaking")
        elif isinstance(frame, LLMContextFrame):
            self._inferences += 1
            # The parent reads this same attribute when it builds the request.
            logger.info(
                "[spike-async] inference #%d trigger=%s active_instruction=(install #%d) %s",
                self._inferences,
                _trigger(frame.context),
                self._installs,
                _fingerprint(self._settings.system_instruction),
            )
        await super().process_frame(frame, direction)


async def _load_report_prompt() -> str:
    """Read the neutral reporting instruction off the event loop.

    Returns:
        The prompt text.

    Raises:
        SpikePromptError: If the file is missing or unreadable.
    """
    try:
        return (await asyncio.to_thread(_REPORT_PROMPT_PATH.read_text, encoding="utf-8")).strip()
    except OSError as exc:
        logger.exception("[spike-async] reporting prompt unreadable: %s", _REPORT_PROMPT_PATH)
        raise SpikePromptError(f"cannot read {_REPORT_PROMPT_PATH}") from exc


async def wire_spike_tool(llm: SpikeLoggingLLMService, settings: AgentSettings) -> LLMContext:
    """Register the fake async tool and return a context that advertises it.

    Args:
        llm: The logging LLM service the tool is registered on.
        settings: Agent settings supplying the delay and the install switch.

    Returns:
        A fresh :class:`LLMContext` carrying the tool schema.

    Raises:
        SpikePromptError: If the reporting prompt is enabled but unreadable.
    """
    delay_s = settings.spike_async_tool_delay_s
    report = await _load_report_prompt() if settings.spike_async_tool_install_report else None

    async def slow_lookup(params: FunctionCallParams) -> None:
        """Sleep, optionally install the reporting instruction, then deliver the result.

        Args:
            params: Pipecat's function-call parameters.

        Raises:
            asyncio.CancelledError: If the session ends mid-sleep.
        """
        call = params.tool_call_id
        logger.info(
            "[spike-async] tool %s started call=%s args=%s; result lands in %.1fs",
            TOOL_NAME,
            call,
            dict(params.arguments),
            delay_s,
        )
        await asyncio.sleep(delay_s)
        if report is not None:
            # Queued on the LLM's own input, so it is processed before the
            # context frame the result triggers, which arrives later on the same queue.
            logger.info("[spike-async] installing report instruction %s", _fingerprint(report))
            await params.llm.queue_frame(
                LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=report))
            )
        logger.info("[spike-async] tool result delivered call=%s", call)
        await params.result_callback(TOOL_RESULT)

    llm.register_function(TOOL_NAME, slow_lookup, cancel_on_interruption=False)
    logger.info(
        "[spike-async] enabled: tool=%s delay=%.1fs install_report=%s",
        TOOL_NAME,
        delay_s,
        report is not None,
    )
    return LLMContext(tools=ToolsSchema(standard_tools=[_TOOL_SCHEMA]))
