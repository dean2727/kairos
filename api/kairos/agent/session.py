"""Identity and room details one agent process needs to join a call (N11)."""

import uuid

from pydantic import BaseModel, ConfigDict


class AgentSession(BaseModel):
    """One conversation: who it belongs to and where it happens.

    Attributes:
        session_id: Conversation id, stamped on every trace row.
        user_id: Whose theta, tape, and baselines this session reads and writes.
        room_url: Daily room the agent joins.
        token: Daily meeting token for the agent's own participant.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    user_id: uuid.UUID
    room_url: str
    token: str | None = None
