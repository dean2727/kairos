"""Turn-state notifications to the browser over Daily app messages (N8/N10).

The frontend cannot infer "deciding" from audio: the gap between speech end and
first audio is exactly where the decision layer runs. So the agent states it.
"""

import logging
from typing import Protocol

from pipecat.transports.daily.transport import DailyOutputTransportMessageFrame, DailyTransport

from kairos.agent.messages import AgentStateMessage, TurnState

logger = logging.getLogger(__name__)


class TurnStateNotifier(Protocol):
    """Publishes turn-state changes to whoever is listening."""

    async def notify_state(self, state: TurnState, move: str | None = None) -> None:
        """Publish a turn state.

        Args:
            state: The state the conversation just entered.
            move: The move chosen for the reply, when one is known.

        Raises:
            Exception: Implementations must not raise; transport failures are
                logged and dropped.
        """
        ...


class NullNotifier:
    """Drops notifications, for pipelines with no client to tell."""

    async def notify_state(self, state: TurnState, move: str | None = None) -> None:
        """Ignore the state change.

        Args:
            state: The state the conversation just entered.
            move: The move chosen for the reply, when one is known.

        Raises:
            Exception: Never.
        """
        logger.debug("turn state %s move %s (no notifier attached)", state, move)


class DailyStateNotifier:
    """Sends turn states to every participant in the Daily room."""

    def __init__(self, transport: DailyTransport) -> None:
        """Bind the notifier to a transport.

        Args:
            transport: The joined Daily transport.

        Raises:
            AttributeError: If the transport exposes no output processor.
        """
        self._transport = transport

    async def notify_state(self, state: TurnState, move: str | None = None) -> None:
        """Broadcast a turn state as a Daily app message.

        Args:
            state: The state the conversation just entered.
            move: The move chosen for the reply, when one is known.

        Raises:
            Exception: Never; a failed notification must not break the call.
        """
        message = AgentStateMessage(state=state, move=move).model_dump(mode="json")
        try:
            await self._transport.output().send_message(
                DailyOutputTransportMessageFrame(message=message)
            )
        except Exception:
            logger.exception("could not send turn state %s to the client", state)
