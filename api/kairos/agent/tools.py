"""Read-only tools the voice model can call (plan 003, G1).

A tool reads something and returns text for Kairos to speak from. It has no
other effect: nothing here clicks, types, writes, or sends. Each tool says how
long it usually takes, and that decides how the conversation waits for it.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pipecat.adapters.schemas.function_schema import FunctionSchema

logger = logging.getLogger(__name__)


class ToolSpeed(StrEnum):
    """How long a tool usually takes."""

    # About a second: the reply waits for the result.
    QUICK = "quick"
    # Seconds to minutes: the conversation carries on and the result is reported later.
    SLOW = "slow"


class VoiceTool(ABC):
    """One read-only source the voice model can ask.

    Attributes:
        name: Function name the model calls.
        description: When to call it, written for the model.
        properties: JSON-schema properties of its arguments.
        required: Names of the arguments that must be present.
        speed: Whether the reply waits for it or the conversation carries on.
    """

    name: str
    description: str
    properties: dict[str, Any]
    required: tuple[str, ...] = ()
    speed: ToolSpeed

    @abstractmethod
    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Read the source and return what it says, written to be spoken from.

        Args:
            arguments: The arguments the model supplied.

        Returns:
            The result as text. It should name its source.

        Raises:
            kairos.agent.errors.ToolFailedError: If the source cannot answer;
                the message is reported to the person as it is.
        """

    async def prefetch(self, transcript: str) -> str | None:
        """Read up front, when the words alone say what to read.

        Called for every turn at the same moment as the readers, so it must be
        cheap to decline. The default declines.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            Text to put in the turn's instruction, or ``None`` to stay out of
            this turn.

        Raises:
            kairos.agent.errors.ToolFailedError: If the source cannot answer.
        """
        return None

    def schema(self) -> FunctionSchema:
        """Describe this tool to the model.

        Returns:
            The function schema built from this tool's attributes.

        Raises:
            AttributeError: If a subclass left a required attribute unset.
        """
        return FunctionSchema(
            name=self.name,
            description=self.description,
            properties=self.properties,
            required=list(self.required),
        )
