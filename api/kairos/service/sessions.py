"""Session lifecycle: create the room, mint the tokens, start the agent (N11).

The agent runs as a task in this process, which is the right shape while there
is one person and one deployment. The seam is the injected runner: moving each
conversation into its own process or machine means passing a different one, not
rewriting this module.
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable

from kairos.agent.pipeline import run_session
from kairos.agent.session import AgentSession
from kairos.agent.settings import AgentSettings, agent_settings
from kairos.models import User
from kairos.repository import Repository, RepositoryError
from kairos.service.daily import DailyClient, DailyError
from kairos.service.schemas import SessionResponse

logger = logging.getLogger(__name__)

SessionRunner = Callable[[AgentSession], Awaitable[None]]


class SessionError(Exception):
    """Base error for session creation."""


class SessionStartError(SessionError):
    """Raised when a session cannot be created or its agent cannot start."""


class SessionManager:
    """Creates conversations and owns the agent tasks running them."""

    def __init__(
        self,
        *,
        repo: Repository,
        daily: DailyClient,
        runner: SessionRunner | None = None,
        settings: AgentSettings | None = None,
    ) -> None:
        """Wire the manager to its collaborators.

        Args:
            repo: Repository for user rows and the tape.
            daily: Client that creates rooms and tokens.
            runner: Coroutine that runs one conversation; defaults to the
                in-process pipeline.
            settings: Agent settings; loaded from the environment when omitted.

        Raises:
            kairos.config.ConfigError: If agent settings fail validation.
        """
        self._repo = repo
        self._daily = daily
        self._settings = settings or agent_settings()
        self._runner = runner or self._run_in_process
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}

    @property
    def active_sessions(self) -> int:
        """How many conversations are currently running."""
        return len(self._tasks)

    async def _run_in_process(self, session: AgentSession) -> None:
        """Run one conversation's pipeline in this process.

        Args:
            session: The session to run.

        Raises:
            kairos.config.ConfigError: If required settings are missing.
        """
        await run_session(session, self._repo, settings=self._settings)

    async def _ensure_user(self, user_token: uuid.UUID | None) -> uuid.UUID:
        """Resolve the caller's identity, minting one on a first visit.

        Args:
            user_token: Token from a previous session, if the caller has one.

        Returns:
            The user id this conversation belongs to.

        Raises:
            SessionStartError: If the user row cannot be read or created
                (wraps ``RepositoryError``).
        """
        try:
            if user_token is not None and await self._repo.get_user(user_token) is not None:
                return user_token
            user = User(id=user_token) if user_token is not None else User()
            await self._repo.add_user(user)
            logger.info("registered user %s", user.id)
            return user.id
        except RepositoryError as exc:
            logger.exception("could not resolve the caller's identity")
            raise SessionStartError(f"identity lookup failed: {exc}") from exc

    def _watch(self, session_id: uuid.UUID, task: asyncio.Task) -> None:
        """Log how an agent task ended and stop tracking it.

        Args:
            session_id: The session the task was running.
            task: The finished task.

        Raises:
            Exception: Never; the task's exception is logged, not re-raised.
        """
        self._tasks.pop(session_id, None)
        if task.cancelled():
            logger.info("session %s cancelled", session_id)
            return
        error = task.exception()
        if error is not None:
            logger.error("session %s ended with an error: %r", session_id, error)
        else:
            logger.info("session %s ended", session_id)

    async def start(self, user_token: uuid.UUID | None) -> SessionResponse:
        """Create a conversation and start its agent.

        Args:
            user_token: The caller's identity token, if they have one.

        Returns:
            The joining details for the browser.

        Raises:
            SessionStartError: If the room, tokens, identity, or agent task
                cannot be set up.
        """
        user_id = await self._ensure_user(user_token)
        session_id = uuid.uuid4()
        try:
            room = await self._daily.create_room()
            agent_token = await self._daily.create_token(
                room.name, is_owner=True, user_name=self._settings.bot_name
            )
            user_meeting_token = await self._daily.create_token(
                room.name, is_owner=False, user_name="you"
            )
        except DailyError as exc:
            logger.exception("could not provision a room for session %s", session_id)
            raise SessionStartError(f"room provisioning failed: {exc}") from exc

        session = AgentSession(
            session_id=session_id, user_id=user_id, room_url=room.url, token=agent_token
        )
        task = asyncio.create_task(self._runner(session), name=f"session-{session_id}")
        self._tasks[session_id] = task
        task.add_done_callback(lambda finished: self._watch(session_id, finished))
        logger.info("session %s started for user %s in %s", session_id, user_id, room.name)

        return SessionResponse(
            session_id=session_id,
            user_token=user_id,
            room_url=room.url,
            token=user_meeting_token,
            bot_name=self._settings.bot_name,
            expires_at=room.expires_at,
        )

    async def shutdown(self) -> None:
        """Cancel every running conversation and wait for them to finish.

        Raises:
            asyncio.CancelledError: If shutdown is itself cancelled.
        """
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("all sessions stopped")
