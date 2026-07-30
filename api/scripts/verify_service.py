"""N11 acceptance check: rooms, identity, agent spawn, and the tape per turn.

Runs with no network and no API keys (Daily and the agent are faked):

    cd api && uv run python scripts/verify_service.py

Checks:
    1. A first-time caller is minted an identity token; sending it back gets the
       same one, so the long relationship survives a page reload.
    2. Each call gets its own conversation id and its own private room, with a
       meeting token for the caller and a separate owner token for the agent.
    3. Starting a session spawns exactly one agent for it, and the manager can
       account for and cancel what is running.
    4. A room-provisioning failure surfaces as a 503 rather than a half-started
       session, and nothing is left running.
    5. The endpoints answer over HTTP with the schemas the browser generates
       its types from.
    6. A turn writes a full trace row plus its downstream in-session signals,
       and the response is attached to the same row.
"""

import asyncio
import logging
import sys
import uuid

from fastapi.testclient import TestClient

from kairos.agent.session import AgentSession
from kairos.agent.signals import (
    DETECTOR_BARGE_IN,
    DETECTOR_COMPLETED,
    DETECTOR_REPHRASE,
    TurnRecorder,
)
from kairos.logging_conf import setup_logging
from kairos.models import Trace, User
from kairos.service.app import create_app
from kairos.service.daily import DailyError, DailyRoom
from kairos.service.schemas import SessionResponse
from kairos.service.sessions import SessionManager, SessionStartError

logger = logging.getLogger(__name__)


class VerificationError(Exception):
    """Raised when an acceptance condition does not hold."""


class FakeRepository:
    """In-memory stand-in for the slice of ``Repository`` the service uses."""

    def __init__(self) -> None:
        """Initialize empty in-memory stores.

        Raises:
            MemoryError: Effectively never.
        """
        self.users: dict[uuid.UUID, User] = {}
        self.traces: dict[uuid.UUID, Trace] = {}
        self.signals: list = []

    async def add_user(self, user: User) -> None:
        """Store a user.

        Args:
            user: The user to store.

        Raises:
            KeyError: Effectively never.
        """
        self.users[user.id] = user

    async def get_user(self, user_id: uuid.UUID) -> User | None:
        """Fetch a user.

        Args:
            user_id: The user's id.

        Returns:
            The user, or ``None`` if absent.

        Raises:
            KeyError: Effectively never.
        """
        return self.users.get(user_id)

    async def insert_trace(self, trace: Trace) -> None:
        """Store a trace row.

        Args:
            trace: The trace to store.

        Raises:
            KeyError: Effectively never.
        """
        self.traces[trace.id] = trace

    async def update_trace_response(self, trace_id: uuid.UUID, response: str) -> None:
        """Attach a response to a stored trace.

        Args:
            trace_id: The trace to update.
            response: The response text.

        Raises:
            KeyError: If the trace is absent.
        """
        self.traces[trace_id] = self.traces[trace_id].model_copy(update={"response": response})

    async def add_signal(self, signal) -> None:
        """Store a behavioral signal.

        Args:
            signal: The signal to store.

        Raises:
            MemoryError: Effectively never.
        """
        self.signals.append(signal)


class FakeDaily:
    """Daily client stand-in that records what it was asked to create."""

    def __init__(self, *, fail: bool = False) -> None:
        """Start with an empty log.

        Args:
            fail: Whether room creation should fail.

        Raises:
            TypeError: Never.
        """
        self.fail = fail
        self.rooms: list[str] = []
        self.tokens: list[tuple[str, bool, str]] = []

    async def create_room(self) -> DailyRoom:
        """Create a fake room.

        Returns:
            The created room.

        Raises:
            DailyError: If this client was configured to fail.
        """
        if self.fail:
            raise DailyError("simulated Daily outage")
        name = f"kairos-{len(self.rooms)}"
        self.rooms.append(name)
        return DailyRoom(name=name, url=f"https://example.daily.co/{name}", expires_at=0)

    async def create_token(self, room_name: str, *, is_owner: bool, user_name: str) -> str:
        """Mint a fake meeting token.

        Args:
            room_name: Room the token is for.
            is_owner: Whether the holder administers the room.
            user_name: Display name.

        Returns:
            The token.

        Raises:
            DailyError: Never.
        """
        self.tokens.append((room_name, is_owner, user_name))
        return f"token-{room_name}-{'owner' if is_owner else 'guest'}"


class FakeAgent:
    """Records the sessions it was asked to run and stays running."""

    def __init__(self) -> None:
        """Start with no sessions.

        Raises:
            MemoryError: Effectively never.
        """
        self.sessions: list[AgentSession] = []
        self.started = asyncio.Event()

    async def run(self, session: AgentSession) -> None:
        """Pretend to run a conversation until cancelled.

        Args:
            session: The session to run.

        Raises:
            asyncio.CancelledError: When the manager shuts the session down.
        """
        self.sessions.append(session)
        self.started.set()
        await asyncio.sleep(3600)


def _check(label: str, condition: bool) -> None:
    """Assert one acceptance condition.

    Args:
        label: Human-readable name of the check.
        condition: The condition that must hold.

    Raises:
        VerificationError: If the condition is false.
    """
    if not condition:
        raise VerificationError(f"check failed: {label}")
    logger.info("ok: %s", label)


async def check_sessions() -> None:
    """Check identity, room provisioning, and agent spawn.

    Raises:
        VerificationError: If a session is not set up as specified.
    """
    repo = FakeRepository()
    daily = FakeDaily()
    agent = FakeAgent()
    manager = SessionManager(repo=repo, daily=daily, runner=agent.run)

    first = await manager.start(None)
    await asyncio.wait_for(agent.started.wait(), timeout=1.0)
    _check("a first-time caller is minted an identity", first.user_token in repo.users)
    _check("the caller gets a room to join", first.room_url.endswith("kairos-0"))
    _check("the caller gets their own meeting token", "guest" in first.token)
    _check(
        "the agent gets a separate owner token",
        daily.tokens[0][1] is True and daily.tokens[1][1] is False,
    )
    _check("exactly one agent is running", manager.active_sessions == 1)
    _check(
        "the agent was handed the session it is running",
        agent.sessions[0].session_id == first.session_id
        and agent.sessions[0].user_id == first.user_token,
    )

    second = await manager.start(first.user_token)
    _check("a returning caller keeps their identity", second.user_token == first.user_token)
    _check("each call is its own conversation", second.session_id != first.session_id)
    _check("each conversation gets its own room", second.room_url != first.room_url)
    _check("both conversations are accounted for", manager.active_sessions == 2)

    await manager.shutdown()
    _check("shutdown stops every running conversation", manager.active_sessions == 0)

    broken = SessionManager(repo=FakeRepository(), daily=FakeDaily(fail=True), runner=agent.run)
    try:
        await broken.start(None)
    except SessionStartError:
        _check("a room outage fails the session start", True)
    else:
        raise VerificationError("a room outage did not fail the session start")
    _check("a failed start leaves nothing running", broken.active_sessions == 0)


def check_http() -> None:
    """Check the endpoints answer with the browser-facing schemas.

    Raises:
        VerificationError: If a response does not match the contract.
    """
    repo = FakeRepository()
    agent = FakeAgent()
    manager = SessionManager(repo=repo, daily=FakeDaily(), runner=agent.run)
    with TestClient(create_app(manager)) as client:
        health = client.get("/health")
        _check("health answers 200", health.status_code == 200)
        _check("health reports no sessions yet", health.json()["active_sessions"] == 0)

        created = client.post("/sessions", json={})
        _check("a session is created with 201", created.status_code == 201)
        payload = SessionResponse.model_validate(created.json())
        _check("the response matches the generated schema", payload.room_url.startswith("https://"))
        _check("the bot name is published to the client", bool(payload.bot_name))
        _check(
            "the session is running behind the endpoint",
            client.get("/health").json()["active_sessions"] == 1,
        )

        returning = client.post("/sessions", json={"user_token": str(payload.user_token)})
        _check(
            "the endpoint honors a returned identity token",
            SessionResponse.model_validate(returning.json()).user_token == payload.user_token,
        )

    with TestClient(
        create_app(
            SessionManager(repo=FakeRepository(), daily=FakeDaily(fail=True), runner=agent.run)
        )
    ) as client:
        failed = client.post("/sessions", json={})
        _check("a room outage surfaces as 503", failed.status_code == 503)


async def check_turn_tape() -> None:
    """Check one turn's row carries its response and its in-session signals.

    Raises:
        VerificationError: If the tape is missing part of the turn.
    """
    repo = FakeRepository()
    user = User()
    await repo.add_user(user)
    trace = Trace(
        user_id=user.id,
        session_id=uuid.uuid4(),
        turn_index=0,
        transcript="i skipped the gym again",
        chosen_arm="mirror",
    )
    await repo.insert_trace(trace)

    recorder = TurnRecorder(user_id=user.id, repo=repo)
    recorder.bind(trace.id)
    await recorder.on_rephrase(0.91)
    await recorder.on_barge_in(820.0)
    await recorder.on_response_completed()
    await recorder.attach_response("So the streak is the part you are asking me to let go of.")

    stored = repo.traces[trace.id]
    _check(
        "the response is attached to the turn's row", stored.response.startswith("So the streak")
    )
    detectors = {signal.detector for signal in repo.signals}
    _check(
        "the row carries its downstream in-session signals",
        {DETECTOR_REPHRASE, DETECTOR_BARGE_IN, DETECTOR_COMPLETED} <= detectors,
    )
    _check(
        "every signal points at the turn it is about",
        all(signal.trace_id == trace.id for signal in repo.signals),
    )

    orphan = TurnRecorder(user_id=user.id, repo=repo)
    before = len(repo.signals)
    await orphan.on_barge_in(100.0)
    _check(
        "a signal with no turn to attach to is dropped, not invented", len(repo.signals) == before
    )


async def main() -> int:
    """Run every N11 acceptance check.

    Returns:
        Process exit code: 0 on success, 1 on the first failed check.

    Raises:
        VerificationError: Propagated after logging when a check fails.
    """
    setup_logging()
    try:
        await check_sessions()
        check_http()
        await check_turn_tape()
    except VerificationError:
        logger.exception("N11 verification failed")
        return 1
    logger.info("all N11 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
