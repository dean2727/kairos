"""Verify the Google SSO surface without calling Google (N22).

Google's own verification is exercised only in the browser; what this checks is
everything Kairos owns around it: the session token round-trips, a tampered or
expired token is refused, no data endpoint answers without one, and a device
token opens sessions and nothing else.

    cd api && uv run python scripts/verify_auth.py
"""

import logging
import os
import sys
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from fastapi.testclient import TestClient

from kairos.agent.messages import TurnMode
from kairos.logging_conf import setup_logging
from kairos.models import User
from kairos.service.auth import (
    InvalidSessionTokenError,
    auth_settings,
    mint_device_token,
    mint_session_token,
    read_session_token,
)
from kairos.service.schemas import SessionResponse

logger = logging.getLogger(__name__)

# The accounts here are made up, so a local ALLOWED_EMAILS must not apply to them.
os.environ["ALLOWED_EMAILS"] = "[]"

# Every route that must refuse an anonymous caller, as (method, path).
_GUARDED: tuple[tuple[str, str], ...] = (
    ("GET", "/auth/me"),
    ("POST", "/sessions"),
    ("GET", "/mirror"),
    ("POST", f"/mirror/facts/{uuid.uuid4()}/confirm"),
    ("POST", f"/mirror/facts/{uuid.uuid4()}/contest"),
    ("GET", f"/mirror/facts/{uuid.uuid4()}/tape"),
    ("POST", f"/mirror/traits/{uuid.uuid4()}/annotate"),
)


class _StubRepo:
    """A repository that knows exactly one user."""

    def __init__(self, user: User) -> None:
        """Hold the one user this stub recognizes.

        Args:
            user: The user ``get_user`` will return for a matching id.
        """
        self._user = user

    async def get_user(self, user_id: uuid.UUID) -> User | None:
        """Return the known user when the id matches.

        Args:
            user_id: The id being looked up.

        Returns:
            The user, or ``None``.

        Raises:
            Exception: Never.
        """
        return self._user if user_id == self._user.id else None


class _StubSessions:
    """A session manager that starts nothing and hands back a fixed room."""

    async def start(
        self, user_id: uuid.UUID, resume_session_id: uuid.UUID | None, turn_mode: TurnMode
    ) -> SessionResponse:
        """Pretend to start a conversation.

        Args:
            user_id: Who asked.
            resume_session_id: Conversation to continue, if any.
            turn_mode: Who ends the person's turn.

        Returns:
            A placeholder room.

        Raises:
            Exception: Never.
        """
        return SessionResponse(
            session_id=resume_session_id or uuid.uuid4(),
            room_url="https://example.daily.co/stub",
            token="stub",
            bot_name="Kairos",
            expires_at=2**31 - 1,
        )


def check_token_round_trip() -> None:
    """A minted token names the user it was minted for.

    Raises:
        AssertionError: If the subject does not survive the round trip.
    """
    user_id = uuid.uuid4()
    token, expires_at = mint_session_token(user_id)
    assert read_session_token(token) == user_id, "subject did not survive the round trip"
    assert expires_at > datetime.now(UTC).timestamp(), "token minted already expired"
    logger.info("token round trip ok (expires %s)", datetime.fromtimestamp(expires_at, UTC))


def check_tampered_token_refused() -> None:
    """A token signed with the wrong key, or expired, is refused.

    Raises:
        AssertionError: If either bad token is accepted.
    """
    settings = auth_settings()
    forged = jwt.encode(
        {"sub": str(uuid.uuid4()), "iss": settings.jwt_issuer, "exp": 2**31 - 1},
        "not-the-real-secret",
        algorithm=settings.jwt_algorithm,
    )
    try:
        read_session_token(forged)
    except InvalidSessionTokenError:
        logger.info("forged signature refused")
    else:
        raise AssertionError("a token signed with the wrong key was accepted")

    stale = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "iss": settings.jwt_issuer,
            "exp": int((datetime.now(UTC) - timedelta(minutes=1)).timestamp()),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    try:
        read_session_token(stale)
    except InvalidSessionTokenError:
        logger.info("expired token refused")
    else:
        raise AssertionError("an expired token was accepted")


def check_routes_are_guarded() -> None:
    """No data route answers without a valid bearer token.

    Raises:
        AssertionError: If any guarded route answers 200, or if a valid token
            fails to identify its user.
    """
    from kairos.service.app import create_app

    user = User(id=uuid.uuid4(), google_sub="stub-sub", email="stub@example.com")
    app = create_app()
    app.state.repo = _StubRepo(user)

    with TestClient(app) as client:
        app.state.repo = _StubRepo(user)
        for method, path in _GUARDED:
            anonymous = client.request(method, path, json={})
            assert anonymous.status_code == 401, (
                f"{method} {path} answered {anonymous.status_code} without a token"
            )
            bad = client.request(
                method, path, json={}, headers={"authorization": "Bearer nonsense"}
            )
            assert bad.status_code == 401, (
                f"{method} {path} answered {bad.status_code} for a junk token"
            )
        logger.info("all %d guarded routes refuse anonymous and junk tokens", len(_GUARDED))

        token, _ = mint_session_token(user.id)
        me = client.get("/auth/me", headers={"authorization": f"Bearer {token}"})
        assert me.status_code == 200, f"/auth/me refused a valid token ({me.status_code})"
        assert me.json()["id"] == str(user.id), "/auth/me named the wrong user"
        logger.info("valid token identifies %s", me.json()["email"])

        # A token for a user this deployment does not have reads as signed out.
        stranger, _ = mint_session_token(uuid.uuid4())
        unknown = client.get("/auth/me", headers={"authorization": f"Bearer {stranger}"})
        assert unknown.status_code == 401, (
            f"a token for an unknown user answered {unknown.status_code}"
        )
        logger.info("token for an unknown user refused")

        assert client.get("/health").status_code == 200, "/health should stay open"
        logger.info("/health stays open")

        app.state.sessions = _StubSessions()
        opened = client.post("/sessions", json={}, headers={"authorization": f"Bearer {token}"})
        assert opened.status_code == 201, (
            f"a browser token could not open a session ({opened.status_code})"
        )
        device, _ = mint_device_token(user.id)
        device_header = {"authorization": f"Bearer {device}"}
        opened = client.post("/sessions", json={}, headers=device_header)
        assert opened.status_code == 201, (
            f"a device token could not open a session ({opened.status_code})"
        )
        for method, path in _GUARDED:
            if path == "/sessions":
                continue
            answer = client.request(method, path, json={}, headers=device_header)
            assert answer.status_code == 401, (
                f"{method} {path} answered {answer.status_code} for a device token"
            )
        logger.info("device token opens sessions and is refused on every other route")
        try:
            read_session_token(device)
        except InvalidSessionTokenError:
            logger.info("device token is not a browser token")
        else:
            raise AssertionError("a device token passed as a browser token")


def main() -> int:
    """Run every check.

    Returns:
        Process exit code: 0 when the auth surface holds, 1 otherwise.

    Raises:
        AssertionError: Propagated after logging when a check fails.
    """
    setup_logging()
    try:
        check_token_round_trip()
        check_tampered_token_refused()
        check_routes_are_guarded()
    except Exception:
        logger.exception("auth verification failed")
        return 1
    logger.info("auth verification passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
