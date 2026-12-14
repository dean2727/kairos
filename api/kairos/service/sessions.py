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

from kairos.agent.messages import TurnMode
from kairos.agent.pipeline import run_session
from kairos.agent.session import AgentSession, PriorTurn
from kairos.agent.settings import AgentSettings, agent_settings
from kairos.models import HOLD_SILENCE
from kairos.repository import Repository, RepositoryError
from kairos.service.daily import DailyClient, DailyError
from kairos.service.schemas import SessionResponse

logger = logging.getLogger(__name__)

SessionRunner = Callable[[AgentSession], Awaitable[None]]


class SessionError(Exception):
    """Base error for session creation."""


class SessionStartError(SessionError):
    """Raised when a session cannot be created or its agent cannot start."""


class ConversationNotFoundError(SessionError):
    """Raised when the conversation to continue is not one of the caller's."""


class ConversationLiveError(SessionError):
    """Raised when the conversation to continue is already running."""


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
        self._session_users: dict[uuid.UUID, uuid.UUID] = {}

    @property
    def active_sessions(self) -> int:
        """How many conversations are currently running."""
        return len(self._tasks)

    def is_user_active(self, user_id: uuid.UUID) -> bool:
        """Whether the user has a conversation running right now.

        The Mirror's refresh offer waits for the conversation to *end*, so the
        digest never races the tape it is reading.

        Args:
            user_id: The user to check.

        Returns:
            True while any of the user's sessions is running.
        """
        return any(active == user_id for active in self._session_users.values())

    def is_live(self, session_id: uuid.UUID) -> bool:
        """Whether a conversation is running right now.

        Args:
            session_id: The conversation to check.

        Returns:
            True while its agent task is running.
        """
        return session_id in self._tasks

    async def _resume(
        self, user_id: uuid.UUID, session_id: uuid.UUID
    ) -> tuple[tuple[PriorTurn, ...], int]:
        """Load what a continued conversation needs from the tape.

        Args:
            user_id: The caller; only their own conversations can be continued.
            session_id: The conversation to continue.

        Returns:
            Its most recent turns, oldest first, and the index its next turn
            takes.

        Raises:
            ConversationLiveError: If it is already running.
            ConversationNotFoundError: If the caller has no such conversation.
            SessionStartError: If the tape cannot be read.
        """
        if self.is_live(session_id):
            raise ConversationLiveError("that conversation is already running")
        try:
            newest_first = await self._repo.get_traces(
                user_id, session_id=session_id, limit=self._settings.resume_max_turns
            )
        except RepositoryError as exc:
            logger.exception("could not read conversation %s to continue it", session_id)
            raise SessionStartError(f"could not read the conversation: {exc}") from exc
        if not newest_first:
            raise ConversationNotFoundError("no such conversation")
        # A held silence's words come again, in full, on the turn that followed it.
        history = tuple(
            PriorTurn(said=trace.transcript, reply=trace.response)
            for trace in reversed(newest_first)
            if trace.chosen_arm != HOLD_SILENCE
        )
        return history, max(trace.turn_index for trace in newest_first) + 1

    async def _run_in_process(self, session: AgentSession) -> None:
        """Run one conversation's pipeline in this process.

        Args:
            session: The session to run.

        Raises:
            kairos.config.ConfigError: If required settings are missing.
        """
        await run_session(session, self._repo, settings=self._settings)

    def _watch(self, session_id: uuid.UUID, task: asyncio.Task) -> None:
        """Log how an agent task ended and stop tracking it.

        Args:
            session_id: The session the task was running.
            task: The finished task.

        Raises:
            Exception: Never; the task's exception is logged, not re-raised.
        """
        self._tasks.pop(session_id, None)
        self._session_users.pop(session_id, None)
        if task.cancelled():
            logger.info("session %s cancelled", session_id)
            return
        error = task.exception()
        if error is not None:
            logger.error("session %s ended with an error: %r", session_id, error)
        else:
            logger.info("session %s ended", session_id)

    async def start(
        self,
        user_id: uuid.UUID,
        resume_session_id: uuid.UUID | None = None,
        turn_mode: TurnMode = TurnMode.PUSH_TO_TALK,
    ) -> SessionResponse:
        """Create a conversation, or continue a past one, and start its agent.

        A continued conversation keeps its id, so its new turns join the old
        ones on the tape, and the model is given its recent turns back.

        Args:
            user_id: The signed-in user the conversation belongs to.
            resume_session_id: A past conversation of theirs to continue.
            turn_mode: Who ends the person's turn: their client, or Kairos.

        Returns:
            The joining details for the browser.

        Raises:
            ConversationNotFoundError: If the conversation to continue is not
                one of the caller's.
            ConversationLiveError: If it is already running.
            SessionStartError: If the room, tokens, or agent task cannot be
                set up.
        """
        history: tuple[PriorTurn, ...] = ()
        first_turn_index = 0
        if resume_session_id is not None:
            history, first_turn_index = await self._resume(user_id, resume_session_id)
        session_id = resume_session_id or uuid.uuid4()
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
            session_id=session_id,
            user_id=user_id,
            room_url=room.url,
            token=agent_token,
            history=history,
            first_turn_index=first_turn_index,
            turn_mode=turn_mode,
        )
        task = asyncio.create_task(self._runner(session), name=f"session-{session_id}")
        self._tasks[session_id] = task
        self._session_users[session_id] = user_id
        task.add_done_callback(lambda finished: self._watch(session_id, finished))
        logger.info(
            "session %s %s for user %s in %s",
            session_id,
            f"continued from turn {first_turn_index}" if history else "started",
            user_id,
            room.name,
        )

        return SessionResponse(
            session_id=session_id,
            room_url=room.url,
            token=user_meeting_token,
            bot_name=self._settings.bot_name,
            expires_at=room.expires_at,
            auto_mute_after_s=self._settings.open_mic_auto_mute_s,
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
        self._session_users.clear()
        logger.info("all sessions stopped")
