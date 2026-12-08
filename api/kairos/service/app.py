"""The session HTTP service (N11) + the Mirror endpoints (N13).

One endpoint starts a conversation, one says whether the process is alive,
and the ``/mirror`` router renders and negotiates what Kairos has learned.
Everything else the browser needs happens over the Daily room the first
endpoint hands back.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta

import httpx
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from kairos.db.engine import build_engine, build_session_factory
from kairos.logging_conf import setup_logging
from kairos.memory.llm import DigestLLMClient, default_digest_client
from kairos.models import User
from kairos.repository import PostgresRepository, Repository, RepositoryError
from kairos.service.auth import (
    AccountNotAllowedError,
    CurrentUser,
    InvalidGoogleTokenError,
    SessionOpener,
    auth_settings,
    sign_in_with_google,
)
from kairos.service.daily import DailyClient
from kairos.service.history import router as history_router
from kairos.service.mirror import router as mirror_router
from kairos.service.refresh import RefreshManager
from kairos.service.schemas import (
    AuthUser,
    GoogleSignInRequest,
    HealthResponse,
    SessionRequest,
    SessionResponse,
    SignInResponse,
)
from kairos.service.sessions import (
    ConversationLiveError,
    ConversationNotFoundError,
    SessionManager,
    SessionStartError,
)
from kairos.service.settings import service_settings

logger = logging.getLogger(__name__)


def _auth_user(user: User) -> AuthUser:
    """Render a domain user as the account payload the UI reads.

    Args:
        user: The authenticated user.

    Returns:
        The response-shaped account.

    Raises:
        pydantic.ValidationError: If the domain object is malformed.
    """
    return AuthUser(
        id=user.id,
        email=user.email,
        display_name=user.display_name,
        picture_url=user.picture_url,
    )


def create_app(
    manager: SessionManager | None = None,
    repo: Repository | None = None,
    digest_client: Callable[[], DigestLLMClient] | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        manager: Session manager to serve with. When omitted, one is built at
            startup over the configured database and the Daily API; passing one
            lets a caller run the endpoints against fakes.
        repo: Repository for the Mirror endpoints. Only needed alongside an
            injected ``manager``; the owned path builds its own.
        digest_client: Zero-arg factory for the LLM client the annotate
            endpoint parses with. Defaults to the shared OpenRouter digest
            client, built lazily on first use.

    Returns:
        The configured app.

    Raises:
        kairos.config.ConfigError: If service settings fail validation.
    """
    settings = service_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Hold the database engine, HTTP client, and session manager open.

        Args:
            app: The application whose state carries the shared resources.

        Yields:
            None, for the lifetime of the process.

        Raises:
            kairos.config.ConfigError: If required settings are missing at boot.
        """
        setup_logging()
        # Fail on boot rather than 500 per request: without these, every
        # authenticated route is broken and sign-in cannot work at all.
        auth_settings()
        app.state.digest_client = digest_client or default_digest_client
        stale_after = timedelta(minutes=settings.refresh_stale_minutes)
        if manager is not None:
            app.state.sessions = manager
            app.state.repo = repo
            if repo is not None:
                app.state.refresh = RefreshManager(repo, stale_after=stale_after)
            yield
            await manager.shutdown()
            return

        engine = build_engine()
        http = httpx.AsyncClient(timeout=10.0)
        owned_repo = PostgresRepository(build_session_factory(engine))
        owned = SessionManager(
            repo=owned_repo,
            daily=DailyClient(client=http),
        )
        owned_refresh = RefreshManager(owned_repo, stale_after=stale_after)
        app.state.sessions = owned
        app.state.repo = owned_repo
        app.state.refresh = owned_refresh
        logger.info("session service ready")
        try:
            yield
        finally:
            await owned_refresh.shutdown()
            await owned.shutdown()
            await http.aclose()
            await engine.dispose()
            logger.info("session service stopped")

    app = FastAPI(title="Kairos", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["content-type", "authorization"],
    )

    @app.post("/auth/google", response_model=SignInResponse)
    async def google_sign_in(body: GoogleSignInRequest, request: Request) -> SignInResponse:
        """Trade a Google ID token for a Kairos session token.

        Args:
            body: The credential Google Identity Services gave the browser.
            request: The incoming request (carries the repository).

        Returns:
            The bearer token, its expiry, and the account it speaks for.

        Raises:
            HTTPException: 401 if Google rejects the credential, 403 if the
                account is not allowed here, 503 if the user row cannot be
                read or created.
        """
        repo: Repository | None = getattr(request.app.state, "repo", None)
        if repo is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="repository unavailable"
            )
        try:
            user, token, expires_at = await sign_in_with_google(repo, body.credential)
        except InvalidGoogleTokenError as exc:
            logger.exception("google sign-in rejected")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="google sign-in failed"
            ) from exc
        except AccountNotAllowedError as exc:
            logger.exception("google sign-in refused: account not on the allowlist")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="this account is not allowed here"
            ) from exc
        except RepositoryError as exc:
            logger.exception("google sign-in could not resolve the user row")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        return SignInResponse(access_token=token, expires_at=expires_at, user=_auth_user(user))

    @app.get("/auth/me", response_model=AuthUser)
    async def read_me(user: CurrentUser) -> AuthUser:
        """Report who the bearer token speaks for.

        Args:
            user: The authenticated user.

        Returns:
            The signed-in account.

        Raises:
            HTTPException: 401 if the token is missing or invalid.
        """
        return _auth_user(user)

    @app.post("/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
    async def create_session(request: SessionRequest, user: SessionOpener) -> SessionResponse:
        """Start a conversation, or continue a past one, and return the room.

        Args:
            request: May name a past conversation to continue; identity comes
                from the token.
            user: The authenticated user, from a browser or device token.

        Returns:
            Room URL, meeting token, and session id.

        Raises:
            HTTPException: 401 if not signed in, 404 if the conversation to
                continue is not the caller's, 409 if it is already running,
                503 if the room or agent could not be started.
        """
        try:
            return await app.state.sessions.start(
                user.id, request.resume_session_id, request.turn_mode
            )
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="no such conversation"
            ) from exc
        except ConversationLiveError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail="that conversation is already running"
            ) from exc
        except SessionStartError as exc:
            logger.exception("session start failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Report liveness and how many conversations are running.

        Returns:
            The health payload.

        Raises:
            HTTPException: Never; this endpoint answers whenever the process is
                serving.
        """
        return HealthResponse(active_sessions=app.state.sessions.active_sessions)

    app.include_router(mirror_router)
    app.include_router(history_router)

    return app


app = create_app()
