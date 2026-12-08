"""Past conversations: list them and read one back.

The tape already holds every turn. These endpoints only show the caller their
own rows, grouped by conversation, so one can be re-read or continued.
"""

import logging
import uuid

from fastapi import APIRouter, HTTPException, Request, status

from kairos.models import HOLD_SILENCE
from kairos.repository import Repository, RepositoryError
from kairos.service.auth import CurrentUser
from kairos.service.schemas import (
    ConversationDetail,
    ConversationItem,
    ConversationList,
    ConversationTurn,
)
from kairos.service.settings import service_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _repo(request: Request) -> Repository:
    """Pull the repository off the app state.

    Args:
        request: The incoming request.

    Returns:
        The process-wide repository.

    Raises:
        HTTPException: 503 if the service started without a repository.
    """
    repo = getattr(request.app.state, "repo", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="repository unavailable"
        )
    return repo


def _is_live(request: Request, session_id: uuid.UUID) -> bool:
    """Say whether a conversation is running right now.

    Args:
        request: The incoming request (carries the session manager).
        session_id: The conversation to check.

    Returns:
        True while its agent is running; False if there is no manager.

    Raises:
        AttributeError: Never; a missing manager reads as not live.
    """
    sessions = getattr(request.app.state, "sessions", None)
    return sessions is not None and sessions.is_live(session_id)


@router.get("", response_model=ConversationList)
async def list_conversations(request: Request, user: CurrentUser) -> ConversationList:
    """List the caller's conversations, most recently active first.

    Args:
        request: The incoming request.
        user: The authenticated user.

    Returns:
        One entry per conversation that has anything on the tape.

    Raises:
        HTTPException: 401 if not signed in, 503 on a repository failure.
    """
    try:
        summaries = await _repo(request).list_conversations(
            user.id, limit=service_settings().history_max_conversations
        )
    except RepositoryError as exc:
        logger.exception("conversation list failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return ConversationList(
        conversations=[
            ConversationItem(**summary.model_dump(), live=_is_live(request, summary.session_id))
            for summary in summaries
        ]
    )


@router.get("/{session_id}", response_model=ConversationDetail)
async def read_conversation(
    session_id: uuid.UUID, request: Request, user: CurrentUser
) -> ConversationDetail:
    """Return one of the caller's conversations, oldest turn first.

    Args:
        session_id: The conversation to read.
        request: The incoming request.
        user: The authenticated user.

    Returns:
        The dialogue.

    Raises:
        HTTPException: 401 if not signed in, 404 if the caller has no such
            conversation, 503 on a repository failure.
    """
    try:
        # Filtered by the caller's id, so another account's conversation reads as absent.
        newest_first = await _repo(request).get_traces(
            user.id, session_id=session_id, limit=service_settings().history_max_turns
        )
    except RepositoryError as exc:
        logger.exception("conversation read failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    if not newest_first:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such conversation")
    return ConversationDetail(
        session_id=session_id,
        live=_is_live(request, session_id),
        turns=[
            ConversationTurn(
                kind=trace.decision_kind.value,
                said=trace.transcript,
                reply=trace.response,
                at=trace.created_at,
            )
            for trace in reversed(newest_first)
            # A held silence's words come again, in full, on the turn that followed it.
            if trace.chosen_arm != HOLD_SILENCE
        ],
    )
