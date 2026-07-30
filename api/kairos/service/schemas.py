"""Request and response models for the session endpoint (N11).

These are the single source of truth for the browser's types: the frontend's
TypeScript is generated from these schemas rather than kept in step by hand.
"""

import uuid

from pydantic import BaseModel, ConfigDict, Field


class SessionRequest(BaseModel):
    """Ask for a room to talk in.

    Attributes:
        user_token: The caller's identity token from a previous session. Absent
            means a first-time caller and a new identity is minted. This is a
            bearer token, not an account: MVP has no auth build-out, and the
            long relationship is keyed to whoever holds this token.
    """

    model_config = ConfigDict(frozen=True)

    user_token: uuid.UUID | None = None


class SessionResponse(BaseModel):
    """Everything the browser needs to join and be recognized next time.

    Attributes:
        session_id: Conversation id; every trace row from this call carries it.
        user_token: Identity token to store and send back next time.
        room_url: Daily room to join.
        token: Meeting token for the caller's own participant.
        bot_name: Display name the agent joins under.
        expires_at: Unix timestamp after which the room stops accepting joins.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    user_token: uuid.UUID
    room_url: str
    token: str
    bot_name: str
    expires_at: int


class HealthResponse(BaseModel):
    """Liveness answer.

    Attributes:
        status: ``"ok"`` when the process is serving.
        active_sessions: How many conversations are running right now.
    """

    model_config = ConfigDict(frozen=True)

    status: str = Field("ok")
    active_sessions: int
