"""Daily room and meeting-token creation (N11).

One private room per conversation, with a short expiry, and one token per
participant. Rooms are not reused: a conversation is the unit the tape is keyed
to, so it gets its own place to happen.
"""

import logging
import time
from typing import Any

import httpx

from kairos.config import VoiceSettings, voice_settings
from kairos.service.settings import ServiceSettings, service_settings

logger = logging.getLogger(__name__)

_SECONDS_PER_MINUTE = 60
# One person and one agent; a third participant would not be in the relationship.
_MAX_PARTICIPANTS = 2


class DailyError(Exception):
    """Base error for Daily REST calls."""


class RoomCreateError(DailyError):
    """Raised when a room cannot be created."""


class TokenCreateError(DailyError):
    """Raised when a meeting token cannot be minted."""


class DailyRoom:
    """A created Daily room and the tokens minted for it."""

    def __init__(self, *, name: str, url: str, expires_at: int) -> None:
        """Record a created room.

        Args:
            name: Daily room name.
            url: Joinable room URL.
            expires_at: Unix timestamp the room stops accepting joins.

        Raises:
            TypeError: If ``expires_at`` is not an integer.
        """
        self.name = name
        self.url = url
        self.expires_at = expires_at


class DailyClient:
    """Async client for the slice of the Daily REST API sessions need."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        settings: ServiceSettings | None = None,
        voice: VoiceSettings | None = None,
    ) -> None:
        """Bind the client to an HTTP session and credentials.

        Args:
            client: Shared async HTTP client, so connections are pooled rather
                than rebuilt per session.
            settings: Service settings; loaded from the environment when
                omitted.
            voice: Voice credentials; loaded from the environment when omitted.

        Raises:
            kairos.config.ConfigError: If the Daily key is missing.
        """
        self._client = client
        self._settings = settings or service_settings()
        self._voice = voice or voice_settings()

    @property
    def _headers(self) -> dict[str, str]:
        """Authorization headers for the Daily REST API."""
        return {"Authorization": f"Bearer {self._voice.daily_api_key.get_secret_value()}"}

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON to the Daily API and return the decoded body.

        Args:
            path: API path, e.g. ``"/rooms"``.
            payload: JSON body.

        Returns:
            The decoded response body.

        Raises:
            DailyError: On transport failure, a non-2xx status, or a body that
                is not JSON (wraps ``httpx.HTTPError``).
        """
        url = f"{self._settings.daily_api_url.rstrip('/')}{path}"
        try:
            response = await self._client.post(url, json=payload, headers=self._headers)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.exception("Daily API call to %s failed", path)
            raise DailyError(f"Daily API {path} failed: {exc}") from exc

    async def create_room(self) -> DailyRoom:
        """Create a private, expiring, audio-only room for one conversation.

        Returns:
            The created :class:`DailyRoom`.

        Raises:
            RoomCreateError: If the room cannot be created or the response is
                missing the fields needed to join it.
        """
        expires_at = int(time.time()) + self._settings.room_expiry_minutes * _SECONDS_PER_MINUTE
        body = await self._post(
            "/rooms",
            {
                "privacy": "private",
                "properties": {
                    "exp": expires_at,
                    "max_participants": _MAX_PARTICIPANTS,
                    "enable_prejoin_ui": False,
                    "enable_chat": False,
                    "enable_screenshare": False,
                    "start_video_off": True,
                    "start_audio_off": False,
                },
            },
        )
        name, url = body.get("name"), body.get("url")
        if not name or not url:
            logger.error("Daily room response missing name/url: %s", body)
            raise RoomCreateError("Daily room response did not include a name and url")
        logger.info("created Daily room %s", name)
        return DailyRoom(name=name, url=url, expires_at=expires_at)

    async def create_token(self, room_name: str, *, is_owner: bool, user_name: str) -> str:
        """Mint a meeting token for one participant.

        Args:
            room_name: Room the token grants access to.
            is_owner: Whether the holder may administer the room; the agent
                owns the room it runs, the person does not.
            user_name: Display name for the participant.

        Returns:
            The meeting token.

        Raises:
            TokenCreateError: If the token cannot be minted.
        """
        expires_at = int(time.time()) + self._settings.token_expiry_minutes * _SECONDS_PER_MINUTE
        body = await self._post(
            "/meeting-tokens",
            {
                "properties": {
                    "room_name": room_name,
                    "is_owner": is_owner,
                    "user_name": user_name,
                    "exp": expires_at,
                }
            },
        )
        token = body.get("token")
        if not token:
            logger.error("Daily token response missing token: %s", body)
            raise TokenCreateError("Daily token response did not include a token")
        return token
