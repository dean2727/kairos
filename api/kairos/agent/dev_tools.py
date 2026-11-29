"""Fake tools for exercising the lookup path by voice (plan 003, G1).

Behind ``TOOLS_DEV``, off by default. They read nothing: each returns a fixed,
recognizable sentence, so you can hear which path a reply took. Real sources
arrive with the context broker (G2).
"""

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from kairos.agent.settings import AgentSettings
from kairos.agent.tools import ToolSpeed, VoiceTool

logger = logging.getLogger(__name__)

QUICK_RESULT = "From the dev tool: the blue build is green, forty-two tests passed."
SLOW_RESULT = "From the dev tool: the red build failed on step three."

# Saying this phrase triggers the up-front read instead of a tool call.
_PREFETCH_PHRASE = "test status"
# Roughly an Orca terminal read (0.10 to 0.26 s, plan 003 spike S2).
_QUICK_DELAY_S = 0.2


class DevQuickLookup(VoiceTool):
    """A quick fake lookup that can also answer up front."""

    name = "quick_test_lookup"
    description = (
        "Run the quick test lookup. Call this when the person asks you to run the quick "
        "test lookup or the quick lookup. It needs no arguments: call it straight away."
    )
    # Optional on purpose: a required query made the model ask what to look up
    # whenever the person named the tool without saying what for.
    properties = {"query": {"type": "string", "description": "What to look up, if said."}}
    speed = ToolSpeed.QUICK

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Wait about as long as a real quick read, then return the fixed result.

        Args:
            arguments: Ignored beyond being logged by the caller.

        Returns:
            The fixed quick result.

        Raises:
            asyncio.CancelledError: If the call is interrupted.
        """
        await asyncio.sleep(_QUICK_DELAY_S)
        return QUICK_RESULT

    async def prefetch(self, transcript: str) -> str | None:
        """Answer up front when the person asks for the test status by name.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            The fixed quick result, or ``None`` when the phrase is absent.

        Raises:
            asyncio.CancelledError: If the turn is abandoned.
        """
        if _PREFETCH_PHRASE not in transcript.lower():
            return None
        await asyncio.sleep(_QUICK_DELAY_S)
        return QUICK_RESULT


class DevSlowLookup(VoiceTool):
    """A slow fake lookup whose result lands after a configured delay."""

    name = "slow_test_lookup"
    description = (
        "Start the slow test lookup. Call this when the person asks you to run the slow "
        "test lookup or the slow lookup. It needs no arguments: call it straight away. It "
        "runs in the background and its result arrives later as a separate message."
    )
    # Optional on purpose: a required query made the model ask what to look up
    # whenever the person named the tool without saying what for.
    properties = {"query": {"type": "string", "description": "What to look up, if said."}}
    speed = ToolSpeed.SLOW

    def __init__(self, delay_s: float) -> None:
        """Create the tool.

        Args:
            delay_s: Seconds to wait before the result lands.

        Raises:
            ValueError: If ``delay_s`` is negative.
        """
        if delay_s < 0:
            raise ValueError(f"delay_s must be non-negative: {delay_s}")
        self._delay_s = delay_s

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Wait out the configured delay, then return the fixed result.

        Args:
            arguments: Ignored beyond being logged by the caller.

        Returns:
            The fixed slow result.

        Raises:
            asyncio.CancelledError: If the session ends mid-wait.
        """
        await asyncio.sleep(self._delay_s)
        return SLOW_RESULT


def dev_tools(settings: AgentSettings) -> list[VoiceTool]:
    """Build the fake tool set.

    Args:
        settings: Agent settings supplying the slow tool's delay.

    Returns:
        One quick and one slow fake tool.

    Raises:
        ValueError: If the configured delay is negative.
    """
    return [DevQuickLookup(), DevSlowLookup(settings.tools_dev_slow_delay_s)]
