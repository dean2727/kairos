"""The session HTTP service (N11) + the Mirror endpoints (N13).

One endpoint starts a conversation, one says whether the process is alive,
and the ``/mirror`` router renders and negotiates what Kairos has learned.
Everything else the browser needs happens over the Daily room the first
endpoint hands back.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from kairos.db.engine import build_engine, build_session_factory
from kairos.logging_conf import setup_logging
from kairos.memory.llm import DigestLLMClient, default_digest_client
from kairos.repository import PostgresRepository, Repository
from kairos.service.daily import DailyClient
from kairos.service.mirror import router as mirror_router
from kairos.service.schemas import HealthResponse, SessionRequest, SessionResponse
from kairos.service.sessions import SessionManager, SessionStartError
from kairos.service.settings import service_settings

logger = logging.getLogger(__name__)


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
        app.state.digest_client = digest_client or default_digest_client
        if manager is not None:
            app.state.sessions = manager
            app.state.repo = repo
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
        app.state.sessions = owned
        app.state.repo = owned_repo
        logger.info("session service ready")
        try:
            yield
        finally:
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
        allow_headers=["content-type"],
    )

    @app.post("/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
    async def create_session(request: SessionRequest) -> SessionResponse:
        """Start a conversation and return the room to join.

        Args:
            request: The caller's identity token, if they have one.

        Returns:
            Room URL, meeting token, session id, and the identity token to
            keep for next time.

        Raises:
            HTTPException: 503 if the room or agent could not be started.
        """
        try:
            return await app.state.sessions.start(request.user_token)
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

    return app


app = create_app()
