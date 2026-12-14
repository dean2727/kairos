"""Identity and room details one agent process needs to join a call (N11)."""

import uuid

from pydantic import BaseModel, ConfigDict

from kairos.agent.messages import TurnMode


class PriorTurn(BaseModel):
    """One earlier exchange of a conversation that is being continued.

    Attributes:
        said: What the person said; empty when Kairos spoke unprompted (a
            lookup result it reported on its own).
        reply: What Kairos said, if the turn got an answer.
    """

    model_config = ConfigDict(frozen=True)

    said: str
    reply: str | None = None


class AgentSession(BaseModel):
    """One conversation: who it belongs to and where it happens.

    Attributes:
        session_id: Conversation id, stamped on every trace row. A continued
            conversation keeps the id it had.
        user_id: Whose theta, tape, and baselines this session reads and writes.
        room_url: Daily room the agent joins.
        token: Daily meeting token for the agent's own participant.
        history: Earlier turns to put back in front of the model, oldest
            first. Empty for a new conversation.
        first_turn_index: Index the next turn gets, so a continued
            conversation's rows carry on from where it stopped.
        turn_mode: Who opens and ends the person's turn: the client, Kairos, or both.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    user_id: uuid.UUID
    room_url: str
    token: str | None = None
    history: tuple[PriorTurn, ...] = ()
    first_turn_index: int = 0
    turn_mode: TurnMode = TurnMode.PUSH_TO_TALK
