"""Google SSO: verify Google's ID token, mint and check the Kairos session JWT.

The browser and the API are on different origins, so the session cannot ride a
cookie. Google Identity Services hands the browser an ID token, this module
trades it for a Kairos JWT, and every later call carries that JWT as a bearer
token. Google is only ever asked *who* the caller is — no Google APIs are
called on the user's behalf, so there are no access or refresh tokens to keep.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError
from kairos.models import User
from kairos.repository import Repository, RepositoryError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")

# Google mints ID tokens under one of these two issuers.
_GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")


class AuthError(Exception):
    """Base error for the authentication module."""


class InvalidGoogleTokenError(AuthError):
    """Raised when Google's ID token is absent, malformed, or not ours."""


class AccountNotAllowedError(AuthError):
    """Raised when a verified Google account is not on this deployment's allowlist."""


class InvalidSessionTokenError(AuthError):
    """Raised when a Kairos session JWT is malformed, expired, or unsigned."""


class AuthSettings(BaseSettings):
    """Google client identity and Kairos session-token policy.

    Attributes:
        google_client_id: OAuth client id; ID tokens must carry it as audience.
        jwt_secret: HMAC key for the Kairos session token.
        jwt_ttl_days: How long a session token stays valid. There is no refresh
            flow, so this is also how often a user re-authenticates.
        jwt_algorithm: Signing algorithm for the session token.
        jwt_issuer: ``iss`` claim written and required on session tokens.
        allowed_emails: The only Google accounts that may use this deployment.
            Empty admits any account Google lets through. Set it wherever a
            session can read private sources, such as the Mac's workspace.
        device_jwt_ttl_days: How long a device token (the desk robot's) stays
            valid. It can only open sessions, so it may outlive a browser token.
        device_jwt_audience: ``aud`` claim that marks a token as a device
            token. Browser-token checks pass no audience, so they refuse it.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    # min_length catches the common failure: the key is present in .env but blank,
    # which would otherwise boot a service that can never verify anything.
    google_client_id: str = Field(min_length=1, validation_alias="GOOGLE_CLIENT_ID")
    jwt_secret: SecretStr = Field(min_length=32, validation_alias="JWT_SECRET")
    jwt_ttl_days: int = Field(30, validation_alias="JWT_TTL_DAYS")
    jwt_algorithm: str = Field("HS256", validation_alias="JWT_ALGORITHM")
    jwt_issuer: str = Field("kairos", validation_alias="JWT_ISSUER")
    allowed_emails: list[str] = Field(default_factory=list, validation_alias="ALLOWED_EMAILS")
    device_jwt_ttl_days: int = Field(365, gt=0, validation_alias="DEVICE_JWT_TTL_DAYS")
    device_jwt_audience: str = Field(
        "kairos-device-sessions", min_length=1, validation_alias="DEVICE_JWT_AUDIENCE"
    )


@lru_cache
def auth_settings() -> AuthSettings:
    """Load and cache the authentication settings.

    Returns:
        Validated auth settings.

    Raises:
        ConfigError: If ``GOOGLE_CLIENT_ID`` or ``JWT_SECRET`` is
            missing or malformed.
    """
    try:
        return AuthSettings()
    except Exception as exc:
        logger.exception("auth settings failed validation")
        raise ConfigError(f"auth settings invalid: {exc}") from exc


class GoogleIdentity(User):
    """The subset of Google's ID token claims Kairos stores.

    Attributes:
        google_sub: Google's stable subject claim.
        email: Verified account email.
    """

    google_sub: str
    email: str


def _parse_identity(claims: dict[str, object]) -> GoogleIdentity:
    """Pull the claims Kairos keeps out of a verified ID token.

    Args:
        claims: Verified claim set from Google.

    Returns:
        The identity, with a freshly minted Kairos user id.

    Raises:
        InvalidGoogleTokenError: If ``sub`` is absent or the email is
            unverified, which would let one account claim another's address.
    """
    subject = claims.get("sub")
    email = claims.get("email")
    if not isinstance(subject, str) or not subject:
        raise InvalidGoogleTokenError("Google token carried no subject")
    if not isinstance(email, str) or not email:
        raise InvalidGoogleTokenError("Google token carried no email")
    if claims.get("email_verified") is not True:
        raise InvalidGoogleTokenError("Google account email is not verified")

    name = claims.get("name")
    picture = claims.get("picture")
    return GoogleIdentity(
        google_sub=subject,
        email=email,
        display_name=name if isinstance(name, str) else None,
        picture_url=picture if isinstance(picture, str) else None,
    )


def _verify_google_token_sync(credential: str, client_id: str) -> dict[str, object]:
    """Verify Google's ID token signature, audience, issuer, and expiry.

    Args:
        credential: The raw ID token from Google Identity Services.
        client_id: The OAuth client id the token must be addressed to.

    Returns:
        The verified claim set.

    Raises:
        InvalidGoogleTokenError: If verification fails for any reason (wraps
            ``google.auth.exceptions.GoogleAuthError`` and ``ValueError``).
    """
    try:
        claims = google_id_token.verify_oauth2_token(
            credential, google_requests.Request(), client_id
        )
    except Exception as exc:
        logger.exception("Google ID token verification failed")
        raise InvalidGoogleTokenError(f"Google token rejected: {exc}") from exc
    if claims.get("iss") not in _GOOGLE_ISSUERS:
        raise InvalidGoogleTokenError(f"unexpected token issuer: {claims.get('iss')}")
    return claims


async def verify_google_credential(credential: str) -> GoogleIdentity:
    """Verify a Google ID token without blocking the event loop.

    ``google-auth`` fetches and caches Google's signing keys over synchronous
    HTTP, so the whole verification runs in a worker thread.

    Args:
        credential: The raw ID token from Google Identity Services.

    Returns:
        The verified identity.

    Raises:
        InvalidGoogleTokenError: If the token is rejected or its claims are
            unusable.
        ConfigError: If auth settings are missing.
    """
    settings = auth_settings()
    claims = await asyncio.to_thread(
        _verify_google_token_sync, credential, settings.google_client_id
    )
    return _parse_identity(claims)


def mint_session_token(user_id: uuid.UUID) -> tuple[str, int]:
    """Sign a Kairos session token for a user.

    Args:
        user_id: The user the token speaks for.

    Returns:
        The encoded token and its expiry as a Unix timestamp.

    Raises:
        ConfigError: If auth settings are missing.
    """
    settings = auth_settings()
    now = datetime.now(UTC)
    expires_at = now + timedelta(days=settings.jwt_ttl_days)
    token = jwt.encode(
        {
            "sub": str(user_id),
            "iss": settings.jwt_issuer,
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return token, int(expires_at.timestamp())


def mint_device_token(user_id: uuid.UUID) -> tuple[str, int]:
    """Sign a device token: one that may open sessions and do nothing else.

    Args:
        user_id: The user the device speaks for.

    Returns:
        The encoded token and its expiry as a Unix timestamp.

    Raises:
        ConfigError: If auth settings are missing.
    """
    settings = auth_settings()
    now = datetime.now(UTC)
    expires_at = now + timedelta(days=settings.device_jwt_ttl_days)
    token = jwt.encode(
        {
            "sub": str(user_id),
            "iss": settings.jwt_issuer,
            "aud": settings.device_jwt_audience,
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return token, int(expires_at.timestamp())


def read_device_token(token: str) -> uuid.UUID:
    """Verify a device token and return who it speaks for.

    Args:
        token: The encoded device token.

    Returns:
        The user id from the ``sub`` claim.

    Raises:
        InvalidSessionTokenError: If the signature, issuer, audience, expiry,
            or subject is bad (wraps ``jwt.PyJWTError`` and ``ValueError``).
        ConfigError: If auth settings are missing.
    """
    settings = auth_settings()
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            audience=settings.device_jwt_audience,
            options={"require": ["sub", "exp", "iss", "aud"]},
        )
        return uuid.UUID(str(claims["sub"]))
    except Exception as exc:
        logger.exception("device token rejected")
        raise InvalidSessionTokenError(f"device token rejected: {exc}") from exc


def _is_device_token(token: str) -> bool:
    """Say whether a token claims to be a device token, before verifying it.

    Only picks which check to run; the chosen check still verifies everything.

    Args:
        token: The encoded token.

    Returns:
        ``True`` when the unverified claims carry an audience.

    Raises:
        Exception: Never; an unreadable token reads as a browser token, whose
            check then refuses it.
    """
    try:
        claims = jwt.decode(token, options={"verify_signature": False})
    except jwt.PyJWTError:
        return False
    return "aud" in claims


def read_session_token(token: str) -> uuid.UUID:
    """Verify a Kairos session token and return who it speaks for.

    Args:
        token: The encoded session token.

    Returns:
        The user id from the ``sub`` claim.

    Raises:
        InvalidSessionTokenError: If the signature, issuer, expiry, or subject
            is bad (wraps ``jwt.PyJWTError`` and ``ValueError``).
        ConfigError: If auth settings are missing.
    """
    settings = auth_settings()
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={"require": ["sub", "exp", "iss"]},
        )
        return uuid.UUID(str(claims["sub"]))
    except Exception as exc:
        logger.exception("session token rejected")
        raise InvalidSessionTokenError(f"session token rejected: {exc}") from exc


_bearer = HTTPBearer(auto_error=False)


def account_allowed(email: str | None) -> bool:
    """Say whether an account may use this deployment.

    Args:
        email: The account's verified email, if it has one on record.

    Returns:
        ``True`` when no allowlist is set, or the email is on it.

    Raises:
        ConfigError: If auth settings are missing.
    """
    allowed = {entry.strip().lower() for entry in auth_settings().allowed_emails}
    return not allowed or (email is not None and email.strip().lower() in allowed)


def _signed_out() -> HTTPException:
    """Build the 401 every bad or missing credential gets.

    Returns:
        The exception to raise.

    Raises:
        Exception: Never.
    """
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="sign-in required",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _load_user(request: Request, user_id: uuid.UUID) -> User:
    """Load the user a verified token names, and hold them to the allowlist.

    Args:
        request: The incoming request (carries the repository).
        user_id: The verified subject.

    Returns:
        The user.

    Raises:
        HTTPException: 401 if this deployment has no such user; 403 if the
            account is not on the allowlist; 503 if the repository is
            unavailable or failing.
    """
    repo: Repository | None = getattr(request.app.state, "repo", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="repository unavailable"
        )
    try:
        user = await repo.get_user(user_id)
    except RepositoryError as exc:
        logger.exception("auth user lookup failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    if user is None:
        # Signed token for a deleted row: treat as signed out, not as 404.
        raise _signed_out()
    if not account_allowed(user.email):
        # A token minted before the allowlist existed must not outlive it.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="this account is not allowed here"
        )
    return user


async def current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    """Resolve the signed-in user from the ``Authorization`` header.

    This is the only place a request's identity is established; no endpoint
    takes a user id from the caller, so one account cannot address another's
    data. Device tokens are refused here: they carry an audience, and this
    check accepts none.

    Args:
        request: The incoming request (carries the repository).
        credentials: Parsed bearer credentials, if the header was present.

    Returns:
        The authenticated user.

    Raises:
        HTTPException: 401 if the token is missing, invalid, or names a user
            this deployment does not have; 403 if the account is not on the
            allowlist; 503 if the repository is unavailable or failing.
    """
    if credentials is None or not credentials.credentials:
        raise _signed_out()
    try:
        user_id = read_session_token(credentials.credentials)
    except InvalidSessionTokenError as exc:
        raise _signed_out() from exc
    return await _load_user(request, user_id)


async def session_opener(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    """Resolve who may open a session: a signed-in browser or a device.

    Used by ``POST /sessions`` alone, so a device token reaches nothing else.

    Args:
        request: The incoming request (carries the repository).
        credentials: Parsed bearer credentials, if the header was present.

    Returns:
        The authenticated user.

    Raises:
        HTTPException: 401 if the token is missing, invalid, or names a user
            this deployment does not have; 403 if the account is not on the
            allowlist; 503 if the repository is unavailable or failing.
    """
    if credentials is None or not credentials.credentials:
        raise _signed_out()
    token = credentials.credentials
    read = read_device_token if _is_device_token(token) else read_session_token
    try:
        user_id = read(token)
    except InvalidSessionTokenError as exc:
        raise _signed_out() from exc
    return await _load_user(request, user_id)


CurrentUser = Annotated[User, Depends(current_user)]
"""Dependency alias: annotate an endpoint parameter to require a signed-in user."""

SessionOpener = Annotated[User, Depends(session_opener)]
"""Dependency alias for ``POST /sessions``: a signed-in user or their device."""


async def sign_in_with_google(repo: Repository, credential: str) -> tuple[User, str, int]:
    """Verify a Google credential and resolve it to a Kairos user.

    A returning account is matched on ``google_sub``; a new one gets a fresh
    user row. Anonymous pre-SSO rows are never adopted, so signing in always
    lands on the account's own history.

    Args:
        repo: Repository for reading and creating the user row.
        credential: The raw ID token from Google Identity Services.

    Returns:
        The user, their session token, and the token's expiry timestamp.

    Raises:
        InvalidGoogleTokenError: If Google's token is rejected.
        AccountNotAllowedError: If the account is not on the allowlist. No
            user row is created for it.
        RepositoryError: If the user row cannot be read or created.
        ConfigError: If auth settings are missing.
    """
    identity = await verify_google_credential(credential)
    if not account_allowed(identity.email):
        raise AccountNotAllowedError("account is not on the allowlist")
    existing = await repo.get_user_by_google_sub(identity.google_sub)
    if existing is None:
        await repo.add_user(identity)
        logger.info("registered google user %s", identity.id)
        user: User = identity
    else:
        user = existing
    token, expires_at = mint_session_token(user.id)
    return user, token, expires_at
