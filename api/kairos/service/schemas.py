"""Request and response models for the session endpoint (N11).

These are the single source of truth for the browser's types: the frontend's
TypeScript is generated from these schemas rather than kept in step by hand.
"""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kairos.agent.messages import TurnMode


class SessionRequest(BaseModel):
    """Ask for a room to talk in.

    Carries no identity: the caller is whoever their bearer token says they
    are, so a session can never be opened against someone else's account.

    Attributes:
        resume_session_id: A past conversation of the caller's to continue.
            Omitted, a new conversation starts.
        turn_mode: Who opens and ends the person's turn. ``push_to_talk``:
            the client, with its talk toggle. ``auto``: the client opens it
            and Kairos ends it (the desk robot). ``open_mic``: Kairos does
            both, on a microphone the client leaves on (the web page).
    """

    model_config = ConfigDict(frozen=True)

    resume_session_id: uuid.UUID | None = None
    turn_mode: TurnMode = TurnMode.PUSH_TO_TALK


class SessionResponse(BaseModel):
    """Everything the browser needs to join the conversation.

    Attributes:
        session_id: Conversation id; every trace row from this call carries it.
        room_url: Daily room to join.
        token: Meeting token for the caller's own participant.
        bot_name: Display name the agent joins under.
        expires_at: Unix timestamp after which the room stops accepting joins.
        auto_mute_after_s: For a client that leaves its microphone on: seconds
            with nothing said after which it should mute itself. Zero means
            never.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    room_url: str
    token: str
    bot_name: str
    expires_at: int
    auto_mute_after_s: int = 0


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


class ConversationItem(BaseModel):
    """One past conversation, as an entry in the history list.

    Attributes:
        session_id: The conversation's id.
        started_at: When it began.
        last_at: When it was last active.
        turns: How many times the person spoke in it.
        opening: The first thing the person said, shown as its title.
        live: Whether it is running right now.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    started_at: datetime
    last_at: datetime
    turns: int
    opening: str
    live: bool


class ConversationList(BaseModel):
    """The caller's past conversations, most recently active first.

    Attributes:
        conversations: The list entries.
    """

    model_config = ConfigDict(frozen=True)

    conversations: list[ConversationItem]


class ConversationTurn(BaseModel):
    """One exchange in a conversation.

    Attributes:
        kind: ``utterance`` when the person spoke; ``async_result`` when
            Kairos reported a lookup on its own.
        said: What the person said; empty on an ``async_result`` turn.
        reply: What Kairos said, if it answered.
        at: When the turn happened.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["utterance", "async_result"]
    said: str
    reply: str | None
    at: datetime


class ConversationDetail(BaseModel):
    """One conversation's dialogue, oldest turn first.

    Attributes:
        session_id: The conversation's id.
        live: Whether it is running right now.
        turns: The dialogue.
    """

    model_config = ConfigDict(frozen=True)

    session_id: uuid.UUID
    live: bool
    turns: list[ConversationTurn]
