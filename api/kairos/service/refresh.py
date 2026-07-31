"""User-triggered Mirror refreshes: the nightly digest, run on demand.

The user controls when memory catches up with the tape. A refresh runs as a
task in the API process — the same shape as the conversation agents — and the
``mirror_refreshes`` table is the durable record the availability logic reads.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta

from kairos.memory import run_tracked_digest
from kairos.models import MirrorRefresh, RefreshStatus
from kairos.repository import Repository

logger = logging.getLogger(__name__)


class RefreshError(Exception):
    """Base error for Mirror refreshes."""


class RefreshInProgressError(RefreshError):
    """Raised when a refresh is requested while one is already running."""


class RefreshManager:
    """Owns the digest tasks users trigger from the Mirror."""

    def __init__(self, repo: Repository, *, stale_after: timedelta) -> None:
        """Wire the manager to its collaborators.

        Args:
            repo: Repository holding the tape, memory tables, and the record.
            stale_after: How long a ``running`` record is trusted. A process
                death leaves the row running forever; past this age it is
                treated as failed so the button can come back.
        """
        self._repo = repo
        self._stale_after = stale_after
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}

    def is_running(self, user_id: uuid.UUID) -> bool:
        """Whether this process is running a refresh for the user right now.

        Args:
            user_id: The user to check.

        Returns:
            True while the user's refresh task is alive.
        """
        task = self._tasks.get(user_id)
        return task is not None and not task.done()

    def _still_running(self, latest: MirrorRefresh | None) -> bool:
        """Whether the latest record says a refresh is in flight and fresh.

        Args:
            latest: The user's most recent refresh record, if any.

        Returns:
            True for an unexpired ``running`` record.
        """
        if latest is None or latest.status is not RefreshStatus.RUNNING:
            return False
        return datetime.now(UTC) - latest.started_at < self._stale_after

    async def state(
        self, user_id: uuid.UUID, *, in_conversation: bool
    ) -> tuple[bool, bool, datetime | None]:
        """What the Mirror should show: run in flight, offer, last success.

        A refresh is offered when the tape has grown past the start of the
        last successful run and the user is not mid-conversation — a session
        still running means its turns are still landing on the tape.

        Args:
            user_id: The signed-in user.
            in_conversation: Whether the user has a session running.

        Returns:
            ``(running, available, last_refreshed_at)``.

        Raises:
            RepositoryError: On any read failure.
        """
        latest = await self._repo.get_latest_refresh(user_id)
        running = self.is_running(user_id) or self._still_running(latest)
        succeeded = await self._repo.get_latest_refresh(user_id, RefreshStatus.SUCCEEDED)
        last_refreshed_at = None if succeeded is None else succeeded.finished_at

        if running or in_conversation:
            return running, False, last_refreshed_at

        newest_trace = await self._repo.get_latest_trace_time(user_id)
        if newest_trace is None:
            return False, False, last_refreshed_at
        available = succeeded is None or newest_trace > succeeded.started_at
        return False, available, last_refreshed_at

    async def start(self, user_id: uuid.UUID) -> None:
        """Kick off a refresh for the user.

        Args:
            user_id: The signed-in user.

        Raises:
            RefreshInProgressError: If one is already running for them.
            RepositoryError: If the in-flight record cannot be read.
        """
        if self.is_running(user_id) or self._still_running(
            await self._repo.get_latest_refresh(user_id)
        ):
            raise RefreshInProgressError(f"a refresh is already running for {user_id}")
        task = asyncio.create_task(self._run(user_id), name=f"refresh-{user_id}")
        self._tasks[user_id] = task
        task.add_done_callback(lambda finished: self._watch(user_id, finished))
        logger.info("mirror refresh started for user %s", user_id)

    async def _run(self, user_id: uuid.UUID) -> None:
        """Run the digest; the record is written by ``run_tracked_digest``.

        Args:
            user_id: The user to derive for.

        Raises:
            Exception: Never; failures are logged and land in the record.
        """
        try:
            result = await run_tracked_digest(user_id, self._repo)
            logger.info(
                "mirror refresh for %s: %d traces -> %d facts, %d traits",
                user_id,
                result.trace_count,
                result.fact_count,
                result.trait_count,
            )
        except Exception:
            # Task boundary: anything unhandled here would die silently in the
            # event loop; the record already carries the failed status.
            logger.exception("mirror refresh failed for user %s", user_id)

    def _watch(self, user_id: uuid.UUID, task: asyncio.Task) -> None:
        """Stop tracking a finished refresh task.

        Args:
            user_id: The user the task ran for.
            task: The finished task.

        Raises:
            Exception: Never.
        """
        self._tasks.pop(user_id, None)

    async def shutdown(self) -> None:
        """Cancel any running refreshes and wait for them to wind down.

        Cancelled runs stay ``running`` in the record until the staleness
        window expires, which is exactly the recovery path a crash takes.

        Raises:
            asyncio.CancelledError: If shutdown is itself cancelled.
        """
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("all mirror refreshes stopped")
