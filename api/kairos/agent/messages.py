"""The app-message protocol between the browser and the agent (N8/N10).

Both directions are Pydantic models: inbound because it is untrusted client
input and must be validated before it moves a turn boundary, outbound because
the frontend's TypeScript types are generated from these schemas rather than
hand-maintained alongside them.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

PTT_MESSAGE_TYPE = "kairos.ptt"
STATE_MESSAGE_TYPE = "kairos.state"


class TurnState(StrEnum):
    """Where the conversation is, as far as the agent knows.

    The frontend's turn machine mirrors these states; ``deciding`` is its own
    state because the decision layer runs between speech end and first audio,
    and hiding that would misrepresent what the system is doing. ``responding``
    covers the stretch after the decision settles but before the first audio
    arrives, so a slow answer never reads as the agent having gone idle.
    """

    IDLE = "idle"
    LISTENING = "listening"
    DECIDING = "deciding"
    RESPONDING = "responding"
    SPEAKING = "speaking"


class TurnMode(StrEnum):
    """Who ends the person's turn.

    ``push_to_talk``: the client does, with ``up`` (the web page's talk
    toggle). ``auto``: Kairos does, when the person sounds finished (the desk
    robot, which only opens turns). ``open_mic``: Kairos opens the turn too,
    when it hears speech on a microphone the client leaves on (the web page,
    hands-free).
    """

    PUSH_TO_TALK = "push_to_talk"
    AUTO = "auto"
    OPEN_MIC = "open_mic"


class PushToTalkState(StrEnum):
    """Whether the client's talk toggle currently has the mic open.

    ``down`` / ``up`` name the mic edges (open / closed), not a held gesture —
    the UI toggles on each press.
    """

    DOWN = "down"
    UP = "up"


class PushToTalkMessage(BaseModel):
    """Client to agent: the talk button changed state."""

    model_config = ConfigDict(frozen=True)

    type: Literal["kairos.ptt"] = PTT_MESSAGE_TYPE
    state: PushToTalkState
    # Only read on ``down`` over a reply: the reply carries on until words are
    # heard, so a cough or a laugh does not cut it off.
    wait_for_words: bool = False


class AgentStateMessage(BaseModel):
    """Agent to client: the turn state changed."""

    model_config = ConfigDict(frozen=True)

    type: Literal["kairos.state"] = STATE_MESSAGE_TYPE
    state: TurnState
    # The move Kairos chose for the reply (an arm name), so a body can show it.
    # Set while responding and speaking, and on listening when it chose to hold silence.
    move: str | None = None
