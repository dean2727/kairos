"""Request and response models for the session endpoint (N11).

These are the single source of truth for the browser's types: the frontend's
TypeScript is generated from these schemas rather than kept in step by hand.
"""

import uuid

from pydantic import BaseModel, ConfigDict, Field


class SessionRequest(BaseModel):
    """Ask for a room to talk in.

    Carries no identity: the caller is whoever their bearer token says they
    are, so a session can never be opened against someone else's account.
    """

    model_config = ConfigDict(frozen=True)


class SessionResponse(BaseModel):
    """Everything the browser needs to join the conversation.

    Attributes:
        session_id: Conversation id; every trace row from this call carries it.
        room_url: Daily room to join.
        token: Meeting token for the caller's own participant.
        bot_name: Display name the agent joins under.
        expires_at: Unix timestamp after which the room stops accepting joins.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    room_url: str
    token: str
    bot_name: str
    expires_at: int


class GoogleSignInRequest(BaseModel):
    """Trade a Google ID token for a Kairos session.

    Attributes:
        credential: The ID token Google Identity Services handed the browser.
    """

    model_config = ConfigDict(frozen=True)

    credential: str


class AuthUser(BaseModel):
    """The signed-in account, as the UI renders it.

    Attributes:
        id: The Kairos user id.
        email: Google account email.
        display_name: Google profile name, when the account exposes one.
        picture_url: Google avatar URL, when the account exposes one.
    """

    model_config = ConfigDict(frozen=True)

    id: uuid.UUID
    email: str | None = None
    display_name: str | None = None
    picture_url: str | None = None


class SignInResponse(BaseModel):
    """A minted session.

    Attributes:
        access_token: Bearer token for every later call.
        expires_at: Unix timestamp after which the token stops being accepted.
        user: The account the token speaks for.
    """

    model_config = ConfigDict(frozen=True)

    access_token: str
    expires_at: int
    user: AuthUser


class HealthResponse(BaseModel):
    """Liveness answer.

    Attributes:
        status: ``"ok"`` when the process is serving.
        active_sessions: How many conversations are running right now.
    """

    model_config = ConfigDict(frozen=True)

    status: str = Field("ok")
    active_sessions: int
