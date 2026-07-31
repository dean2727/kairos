"""The Mirror endpoints (N13): read what Kairos learned, and negotiate it.

One read endpoint renders everything; three write endpoints are the
negotiated-allocation half of transactive memory (confirm / contest /
annotate). Every write is applied to the current digest *and* appended to the
replay log so it survives the nightly re-derivation.

No endpoint takes a user id: the caller is whoever their bearer token says
they are, so one account cannot read or edit another's Mirror.
"""

import logging
import uuid

from fastapi import APIRouter, HTTPException, Request, status

from kairos.memory.errors import MemoryLayerError
from kairos.memory.mirror import (
    apply_annotation,
    apply_confirm,
    apply_contest,
    parse_annotation,
)
from kairos.memory.settings import memory_settings
from kairos.models import DigestFact, MirrorAction, MirrorActionKind, Trait
from kairos.repository import Repository, RepositoryError
from kairos.service.auth import CurrentUser
from kairos.service.mirror_schemas import (
    AnnotateRequest,
    MirrorDie,
    MirrorException,
    MirrorFact,
    MirrorNarrative,
    MirrorPrecision,
    MirrorRefreshState,
    MirrorResponse,
    MirrorTrait,
    TapeExcerpt,
    TapeResponse,
)
from kairos.service.refresh import RefreshInProgressError, RefreshManager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/mirror", tags=["mirror"])

_CHANNELS = ("behavioral", "stated", "user_confirmed")


def _fact_out(fact: DigestFact) -> MirrorFact:
    """Convert a domain fact to its Mirror rendering.

    Args:
        fact: The domain fact.

    Returns:
        The response-shaped fact.

    Raises:
        pydantic.ValidationError: If the domain object is malformed.
    """
    return MirrorFact(
        id=fact.id,
        text=fact.text,
        verifiable_by_tape=fact.verifiable_by_tape,
        precision=MirrorPrecision(
            behavioral=fact.precision.behavioral,
            stated=fact.precision.stated,
            user_confirmed=fact.precision.user_confirmed,
        ),
        commitment_status=None if fact.commitment_status is None else fact.commitment_status.value,
        disputed=fact.disputed,
        tension=fact.tension,
        supporting_trace_ids=fact.supporting_trace_ids,
        last_attested_at=fact.last_attested_at,
    )


def _trait_out(trait: Trait) -> MirrorTrait:
    """Convert a domain trait to its Mirror rendering.

    Args:
        trait: The domain trait.

    Returns:
        The response-shaped trait.

    Raises:
        pydantic.ValidationError: If the domain object is malformed.
    """
    return MirrorTrait(
        id=trait.id,
        dimension=trait.dimension,
        base_tendency=trait.base_tendency,
        exceptions=[
            MirrorException(
                context=exc.context, direction=exc.direction, user_attested=exc.user_attested
            )
            for exc in trait.exceptions
        ],
        evidence_scope=trait.evidence_scope,
        precision=MirrorPrecision(
            behavioral=trait.precision.behavioral,
            stated=trait.precision.stated,
            user_confirmed=trait.precision.user_confirmed,
        ),
        supporting_fact_ids=trait.supporting_fact_ids,
    )


def _strength(precision: MirrorPrecision) -> float:
    """Strongest single channel — the render weight (channels never merge).

    Args:
        precision: The per-channel precision.

    Returns:
        The maximum channel value.

    Raises:
        AttributeError: If a channel field is missing (schema violation).
    """
    return max(getattr(precision, name) for name in _CHANNELS)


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


def _refresh_manager(request: Request) -> RefreshManager:
    """Pull the refresh manager off the app state.

    Args:
        request: The incoming request.

    Returns:
        The process-wide refresh manager.

    Raises:
        HTTPException: 503 if the service started without one.
    """
    manager = getattr(request.app.state, "refresh", None)
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="refresh unavailable"
        )
    return manager


async def _refresh_state(request: Request, user_id: uuid.UUID) -> MirrorRefreshState:
    """Compute the refresh state the Mirror renders.

    Args:
        request: The incoming request (carries the managers).
        user_id: The signed-in user.

    Returns:
        The current refresh state.

    Raises:
        HTTPException: 503 if the manager is missing or the read fails.
    """
    manager = _refresh_manager(request)
    in_conversation = request.app.state.sessions.is_user_active(user_id)
    try:
        running, available, last_refreshed_at = await manager.state(
            user_id, in_conversation=in_conversation
        )
    except RepositoryError as exc:
        logger.exception("mirror refresh state read failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return MirrorRefreshState(
        running=running, available=available, last_refreshed_at=last_refreshed_at
    )


@router.get("/refresh", response_model=MirrorRefreshState)
async def read_refresh(request: Request, user: CurrentUser) -> MirrorRefreshState:
    """Where the signed-in user's refresh stands (button/message/last run).

    Args:
        request: The incoming request.
        user: The signed-in user, from the bearer token.

    Returns:
        The current refresh state.

    Raises:
        HTTPException: 401 without a valid token, 503 on a read failure.
    """
    return await _refresh_state(request, user.id)


@router.post("/refresh", response_model=MirrorRefreshState, status_code=status.HTTP_202_ACCEPTED)
async def start_refresh(request: Request, user: CurrentUser) -> MirrorRefreshState:
    """Kick off a digest run for the signed-in user.

    Args:
        request: The incoming request.
        user: The signed-in user, from the bearer token.

    Returns:
        The refresh state with the new run in flight.

    Raises:
        HTTPException: 401 without a valid token, 409 if a run is already in
            flight, 503 on a read failure.
    """
    manager = _refresh_manager(request)
    try:
        await manager.start(user.id)
    except RefreshInProgressError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except RepositoryError as exc:
        logger.exception("mirror refresh start failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return await _refresh_state(request, user.id)


async def _find_fact(repo: Repository, user_id: uuid.UUID, fact_id: uuid.UUID) -> DigestFact:
    """Fetch one of the user's facts by id.

    Args:
        repo: The repository.
        user_id: The user's id.
        fact_id: The fact's id.

    Returns:
        The fact.

    Raises:
        HTTPException: 404 if the fact is not the user's, 503 on failure.
    """
    try:
        facts = await repo.get_digest_facts(user_id)
    except RepositoryError as exc:
        logger.exception("mirror fact lookup failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    fact = next((item for item in facts if item.id == fact_id), None)
    if fact is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown fact")
    return fact


@router.get("", response_model=MirrorResponse)
async def read_mirror(request: Request, user: CurrentUser) -> MirrorResponse:
    """Render everything the Mirror shows for the signed-in user.

    Args:
        request: The incoming request (carries the repository).
        user: The authenticated user.

    Returns:
        Facts (most recently attested first), traits (strongest first), the
        latest narrative, and the per-arm posterior dice.

    Raises:
        HTTPException: 401 if not signed in, 503 on a repository failure.
    """
    repo = _repo(request)
    user_id = user.id
    try:
        facts = await repo.get_digest_facts(user_id)
        traits = await repo.get_traits(user_id)
        narrative = await repo.get_latest_narrative(user_id)
        posteriors = await repo.get_posteriors(user_id)
    except RepositoryError as exc:
        logger.exception("mirror read failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    fact_views = sorted(
        (_fact_out(fact) for fact in facts), key=lambda f: f.last_attested_at, reverse=True
    )
    trait_views = sorted(
        (_trait_out(trait) for trait in traits),
        key=lambda t: _strength(t.precision),
        reverse=True,
    )
    dice = [
        MirrorDie(
            arm=arm,
            # phi = [1, features...]: the bias term is the posterior at a
            # neutral turn, which is the honest single-number summary.
            mean=posterior.mean[0],
            stdev=float(posterior.covariance[0][0]) ** 0.5,
            observation_count=posterior.observation_count,
        )
        for arm, posterior in sorted(posteriors.items())
    ]
    return MirrorResponse(
        facts=fact_views,
        traits=trait_views,
        narrative=(
            None
            if narrative is None
            else MirrorNarrative(
                text=narrative.text, version=narrative.version, created_at=narrative.created_at
            )
        ),
        dice=dice,
    )


@router.post("/facts/{fact_id}/confirm", response_model=MirrorFact)
async def confirm_fact(fact_id: uuid.UUID, request: Request, user: CurrentUser) -> MirrorFact:
    """Confirm a fact — the user-confirmed channel, with the behavioral cap.

    On a tape-checkable claim the tape contradicts, this surfaces a tension
    instead of raising precision.

    Args:
        fact_id: The fact being confirmed.
        request: The incoming request (carries the repository).
        user: The authenticated user.

    Returns:
        The updated fact.

    Raises:
        HTTPException: 401 if not signed in, 404 for an unknown fact, 503 on a
            repository failure.
    """
    repo = _repo(request)
    user_id = user.id
    fact = await _find_fact(repo, user_id, fact_id)
    updated = apply_confirm(fact, memory_settings())
    try:
        await repo.update_digest_fact(updated)
        await repo.add_mirror_action(
            MirrorAction(
                user_id=user_id,
                kind=MirrorActionKind.CONFIRM,
                fact_text=fact.text,
                fact_embedding=fact.embedding,
            )
        )
    except RepositoryError as exc:
        logger.exception("mirror confirm failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return _fact_out(updated)


@router.post("/facts/{fact_id}/contest", response_model=MirrorFact)
async def contest_fact(fact_id: uuid.UUID, request: Request, user: CurrentUser) -> MirrorFact:
    """Contest a fact — precision re-widens, the fact is marked disputed.

    The verbatim tape is never deleted; the claim just stops informing the
    readers at full weight.

    Args:
        fact_id: The fact being contested.
        request: The incoming request (carries the repository).
        user: The authenticated user.

    Returns:
        The updated fact.

    Raises:
        HTTPException: 401 if not signed in, 404 for an unknown fact, 503 on a
            repository failure.
    """
    repo = _repo(request)
    user_id = user.id
    fact = await _find_fact(repo, user_id, fact_id)
    updated = apply_contest(fact, memory_settings())
    try:
        await repo.update_digest_fact(updated)
        await repo.add_mirror_action(
            MirrorAction(
                user_id=user_id,
                kind=MirrorActionKind.CONTEST,
                fact_text=fact.text,
                fact_embedding=fact.embedding,
            )
        )
    except RepositoryError as exc:
        logger.exception("mirror contest failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return _fact_out(updated)


@router.post("/traits/{trait_id}/annotate", response_model=MirrorTrait)
async def annotate_trait(
    trait_id: uuid.UUID,
    body: AnnotateRequest,
    request: Request,
    user: CurrentUser,
) -> MirrorTrait:
    """Annotate a trait — parsed into an if-then, injected as a hypothesis.

    The exception arrives ``user_attested``; subsequent behavior confirms it
    (gaining behavioral attestation at the next derivation) or contradicts it
    (surfacing).

    Args:
        trait_id: The trait being annotated.
        body: The annotation text.
        request: The incoming request (carries repository and LLM client).
        user: The authenticated user.

    Returns:
        The updated trait.

    Raises:
        HTTPException: 401 if not signed in, 404 for an unknown trait, 502 if
            the annotation cannot be parsed, 503 on a repository failure.
    """
    repo = _repo(request)
    user_id = user.id
    try:
        traits = await repo.get_traits(user_id)
    except RepositoryError as exc:
        logger.exception("mirror trait lookup failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    trait = next((item for item in traits if item.id == trait_id), None)
    if trait is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown trait")

    client = request.app.state.digest_client()
    try:
        exception = await parse_annotation(trait, body.text, client)
    except MemoryLayerError as exc:
        logger.exception("annotation parse failed")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    updated = apply_annotation(trait, exception)
    try:
        await repo.update_trait(updated)
        await repo.add_mirror_action(
            MirrorAction(
                user_id=user_id,
                kind=MirrorActionKind.ANNOTATE,
                dimension=trait.dimension,
                payload={"context": exception.context, "direction": exception.direction},
            )
        )
    except RepositoryError as exc:
        logger.exception("mirror annotate failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return _trait_out(updated)


@router.get("/facts/{fact_id}/tape", response_model=TapeResponse)
async def fact_tape(fact_id: uuid.UUID, request: Request, user: CurrentUser) -> TapeResponse:
    """Show the tape excerpts behind one claim.

    Args:
        fact_id: The fact whose supporting turns to show.
        request: The incoming request (carries the repository).
        user: The authenticated user.

    Returns:
        The supporting turns, oldest first.

    Raises:
        HTTPException: 401 if not signed in, 404 for an unknown fact, 503 on a
            repository failure.
    """
    repo = _repo(request)
    user_id = user.id
    fact = await _find_fact(repo, user_id, fact_id)
    try:
        traces = await repo.get_traces_by_ids(fact.supporting_trace_ids)
    except RepositoryError as exc:
        logger.exception("mirror tape lookup failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return TapeResponse(
        excerpts=[
            TapeExcerpt(
                transcript=trace.transcript, response=trace.response, created_at=trace.created_at
            )
            for trace in traces
            # Tape rows must belong to the requester, whatever the fact says.
            if trace.user_id == user_id
        ]
    )
