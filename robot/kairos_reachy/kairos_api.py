"""Opening, and continuing, the one Kairos conversation the robot keeps.

Every exchange joins the same conversation. Its id is saved on the robot the
first time Kairos returns it, and sent back as ``resume_session_id`` on every
later join. An id is "established" once a turn has been answered on it: only
then does Kairos know it, so only a provisional id may be replaced when Kairos
says it does not exist.
"""

import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from kairos_reachy.errors import ConversationBusyError, ConversationGoneError, KairosApiError
from kairos_reachy.settings import RobotSettings

logger = logging.getLogger(__name__)

_RETRY_PAUSE_S = 1.0


class SessionInfo(BaseModel):
    """What Kairos returns for a room to talk in."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    session_id: uuid.UUID
    room_url: str
    token: str
    bot_name: str
    expires_at: int


@dataclass(frozen=True)
class SavedThread:
    """The conversation the robot continues.

    Attributes:
        session_id: Its id.
        established: Whether Kairos has answered a turn on it.
    """

    session_id: uuid.UUID
    established: bool


class ThreadStore(Protocol):
    """Where the one conversation id is kept."""

    async def load(self) -> SavedThread | None:
        """Read the saved conversation.

        Returns:
            It, or ``None`` before the first one.

        Raises:
            KairosApiError: If the store exists but cannot be read.
        """
        ...

    async def save(self, thread: SavedThread) -> None:
        """Replace the saved conversation.

        Args:
            thread: The conversation to keep.

        Raises:
            KairosApiError: If it cannot be written.
        """
        ...


class FileThreadStore:
    """Keeps the conversation id in a small JSON file, written atomically."""

    def __init__(self, path: Path) -> None:
        """Point the store at its file.

        Args:
            path: The JSON file.

        Raises:
            TypeError: If ``path`` is not a path.
        """
        self._path = path

    def _read(self) -> SavedThread | None:
        """Read the file.

        Returns:
            The saved conversation, or ``None`` if there is no file.

        Raises:
            KairosApiError: If the file is unreadable or malformed.
        """
        if not self._path.exists():
            return None
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return SavedThread(uuid.UUID(data["session_id"]), bool(data["established"]))
        except (OSError, ValueError, KeyError) as exc:
            logger.exception("thread file %s is unreadable", self._path)
            raise KairosApiError(f"thread file {self._path} is unreadable: {exc}") from exc

    def _write(self, thread: SavedThread) -> None:
        """Write the file through a temporary one, so a crash never leaves half of it.

        Args:
            thread: The conversation to keep.

        Raises:
            KairosApiError: If the file cannot be written.
        """
        payload = {"session_id": str(thread.session_id), "established": thread.established}
        temporary = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(temporary, self._path)
        except OSError as exc:
            logger.exception("could not save the thread to %s", self._path)
            raise KairosApiError(f"could not save the thread: {exc}") from exc

    async def load(self) -> SavedThread | None:
        """Read the saved conversation off the event loop.

        Returns:
            It, or ``None`` before the first one.

        Raises:
            KairosApiError: If the file is unreadable.
        """
        return await asyncio.to_thread(self._read)

    async def save(self, thread: SavedThread) -> None:
        """Save the conversation off the event loop.

        Args:
            thread: The conversation to keep.

        Raises:
            KairosApiError: If the file cannot be written.
        """
        await asyncio.to_thread(self._write, thread)


class KairosApi:
    """Calls the Mac's Kairos API with the robot's device token."""

    def __init__(self, settings: RobotSettings, client: httpx.AsyncClient | None = None) -> None:
        """Create the client.

        Args:
            settings: Robot settings with the API URL and device token.
            client: HTTP client override (inject a fake in tests).

        Raises:
            TypeError: If settings are not :class:`RobotSettings`.
        """
        self._settings = settings
        self._client = client or httpx.AsyncClient(
            base_url=settings.kairos_api_url.rstrip("/"),
            timeout=settings.http_timeout_s,
            headers={"authorization": f"Bearer {settings.kairos_device_token.get_secret_value()}"},
        )

    async def open_session(self, resume_session_id: uuid.UUID | None) -> SessionInfo:
        """Ask Kairos for a room, continuing a conversation if one is named.

        Args:
            resume_session_id: The conversation to continue, or ``None``.

        Returns:
            The room and the conversation's id.

        Raises:
            ConversationGoneError: On 404.
            ConversationBusyError: On 409 (its previous room is still closing).
            KairosApiError: On any other failure, including network errors
                and a refused token.
        """
        body: dict[str, str] = {"turn_mode": "auto"}
        if resume_session_id is not None:
            body["resume_session_id"] = str(resume_session_id)
        try:
            response = await self._client.post("/sessions", json=body)
        except httpx.HTTPError as exc:
            logger.exception("could not reach Kairos at %s", self._settings.kairos_api_url)
            raise KairosApiError(f"could not reach Kairos: {exc}") from exc
        if response.status_code == httpx.codes.NOT_FOUND:
            raise ConversationGoneError(f"conversation {resume_session_id} does not exist")
        if response.status_code == httpx.codes.CONFLICT:
            raise ConversationBusyError(f"conversation {resume_session_id} is still running")
        if response.status_code in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
            raise KairosApiError(
                f"Kairos refused the device token ({response.status_code}); mint a new one"
            )
        if response.status_code != httpx.codes.CREATED:
            raise KairosApiError(f"Kairos answered {response.status_code}: {response.text[:200]}")
        try:
            return SessionInfo.model_validate(response.json())
        except ValueError as exc:
            logger.exception("Kairos returned an unreadable session")
            raise KairosApiError(f"unreadable session from Kairos: {exc}") from exc

    async def aclose(self) -> None:
        """Close the HTTP client.

        Raises:
            httpx.HTTPError: Never in practice.
        """
        await self._client.aclose()


class ThreadKeeper:
    """Joins the one conversation, and keeps its id safe across failures."""

    def __init__(self, api: KairosApi, store: ThreadStore, settings: RobotSettings) -> None:
        """Create the keeper.

        Args:
            api: The Kairos API client.
            store: Where the conversation id is kept.
            settings: Robot settings (pinned id, retry window).

        Raises:
            TypeError: Never in practice.
        """
        self._api = api
        self._store = store
        self._settings = settings
        self._current: SavedThread | None = None

    async def open(self) -> SessionInfo:
        """Open a room on the one conversation, starting it if there is none.

        Returns:
            The room to join.

        Raises:
            ConversationGoneError: If a pinned or established conversation no
                longer exists. Its id is kept; nothing is silently replaced.
            ConversationBusyError: If it stays busy past ``BUSY_RETRY_S``.
            KairosApiError: On network or auth failure; the id is kept.
        """
        pinned = self._settings.kairos_thread_id
        saved = await self._store.load()
        resume = pinned or (None if saved is None else saved.session_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.busy_retry_s
        while True:
            try:
                info = await self._api.open_session(resume)
                break
            except ConversationBusyError:
                if loop.time() >= deadline:
                    raise
                logger.info("conversation %s is still closing its last room; retrying", resume)
                await asyncio.sleep(_RETRY_PAUSE_S)
            except ConversationGoneError:
                if pinned is not None or saved is None or saved.established:
                    logger.exception("conversation %s is gone; keeping its id", resume)
                    raise
                # Never answered a turn, so Kairos never kept it: start the real one.
                logger.info("provisional conversation %s was never kept; starting anew", resume)
                saved = None
                resume = None
        if resume is None:
            await self._store.save(SavedThread(info.session_id, established=False))
            logger.info("started conversation %s", info.session_id)
        # Kairos only continues a conversation it has turns for, so a resumed one is kept.
        self._current = SavedThread(info.session_id, established=resume is not None)
        if resume is not None and saved is not None and not saved.established and pinned is None:
            await self._store.save(self._current)
        return info

    async def mark_established(self) -> None:
        """Note that Kairos has answered a turn on the current conversation.

        Raises:
            KairosApiError: If the id cannot be saved.
        """
        current = self._current
        if current is None or current.established:
            return
        self._current = SavedThread(current.session_id, established=True)
        if self._settings.kairos_thread_id is None:
            await self._store.save(self._current)
