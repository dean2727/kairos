"""Postgres + pgvector implementation of the ``Repository`` protocol."""

import logging
import uuid
from datetime import datetime

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kairos.db.orm import (
    DetectorReliabilityRow,
    DigestFactRow,
    MirrorActionRow,
    MirrorRefreshRow,
    NarrativeRow,
    SignalRow,
    ThetaRow,
    TraceRow,
    TraitRow,
    UserRow,
)
from kairos.models import (
    ArmPosterior,
    ChannelPrecision,
    CommitmentStatus,
    ConversationSummary,
    DecisionKind,
    DetectorReliability,
    DigestFact,
    FeatureValue,
    MirrorAction,
    MirrorActionKind,
    MirrorRefresh,
    Narrative,
    RefreshStatus,
    Signal,
    Trace,
    Trait,
    TraitException,
    User,
)
from kairos.repository.interface import NotFoundError, RepositoryError

logger = logging.getLogger(__name__)


def _user_out(row: UserRow) -> User:
    """Convert a stored user row to the domain model.

    Args:
        row: The stored row.

    Returns:
        The domain user.

    Raises:
        pydantic.ValidationError: If the row violates the model's schema.
    """
    return User(
        id=row.id,
        created_at=row.created_at,
        google_sub=row.google_sub,
        email=row.email,
        display_name=row.display_name,
        picture_url=row.picture_url,
    )


def _features_to_json(features: dict[str, FeatureValue]) -> dict:
    """Serialize a feature map to JSONB-compatible dicts.

    Args:
        features: Feature name to (value, reliability) pairs.

    Returns:
        Plain-dict representation.

    Raises:
        TypeError: If a value is not a ``FeatureValue`` (programming error).
    """
    return {name: fv.model_dump() for name, fv in features.items()}


def _features_from_json(data: dict) -> dict[str, FeatureValue]:
    """Deserialize a JSONB feature map.

    Args:
        data: Stored plain-dict representation.

    Returns:
        Feature name to ``FeatureValue``.

    Raises:
        pydantic.ValidationError: If stored data doesn't match the model.
    """
    return {name: FeatureValue(**fv) for name, fv in data.items()}


class PostgresRepository:
    """Repository backed by Postgres + pgvector via async SQLAlchemy."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        """Initialize the repository.

        Args:
            session_factory: Factory producing ``AsyncSession`` objects.

        Raises:
            TypeError: If ``session_factory`` is not callable.
        """
        self._sessions = session_factory

    async def add_user(self, user: User) -> None:
        """See ``Repository.add_user``.

        Args:
            user: The user to persist.

        Raises:
            RepositoryError: On connection failure or duplicate id.
        """
        try:
            async with self._sessions.begin() as session:
                session.add(
                    UserRow(
                        id=user.id,
                        created_at=user.created_at,
                        google_sub=user.google_sub,
                        email=user.email,
                        display_name=user.display_name,
                        picture_url=user.picture_url,
                    )
                )
        except Exception as exc:
            logger.exception("add_user failed")
            raise RepositoryError(f"add_user failed: {exc}") from exc

    async def get_user(self, user_id: uuid.UUID) -> User | None:
        """See ``Repository.get_user``.

        Args:
            user_id: The user's id.

        Returns:
            The user, or ``None`` if absent.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                row = await session.get(UserRow, user_id)
                return None if row is None else _user_out(row)
        except Exception as exc:
            logger.exception("get_user failed")
            raise RepositoryError(f"get_user failed: {exc}") from exc

    async def get_user_by_google_sub(self, google_sub: str) -> User | None:
        """See ``Repository.get_user_by_google_sub``.

        Args:
            google_sub: Google's stable ``sub`` for the account.

        Returns:
            The user, or ``None`` if no account is linked to that subject.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                row = (
                    await session.execute(select(UserRow).where(UserRow.google_sub == google_sub))
                ).scalar_one_or_none()
                return None if row is None else _user_out(row)
        except Exception as exc:
            logger.exception("get_user_by_google_sub failed")
            raise RepositoryError(f"get_user_by_google_sub failed: {exc}") from exc

    async def list_users(self) -> list[User]:
        """See ``Repository.list_users``.

        Returns:
            All users, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                rows = (
                    await session.execute(select(UserRow).order_by(UserRow.created_at.asc()))
                ).scalars()
                return [_user_out(row) for row in rows]
        except Exception as exc:
            logger.exception("list_users failed")
            raise RepositoryError(f"list_users failed: {exc}") from exc

    async def get_posteriors(self, user_id: uuid.UUID) -> dict[str, ArmPosterior]:
        """See ``Repository.get_posteriors``.

        Args:
            user_id: The user's id.

        Returns:
            Mapping of arm name to posterior.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                rows = (
                    await session.execute(select(ThetaRow).where(ThetaRow.user_id == user_id))
                ).scalars()
                return {row.arm: ArmPosterior(**row.posterior) for row in rows}
        except Exception as exc:
            logger.exception("get_posteriors failed")
            raise RepositoryError(f"get_posteriors failed: {exc}") from exc

    async def upsert_posterior(self, user_id: uuid.UUID, arm: str, posterior: ArmPosterior) -> None:
        """See ``Repository.upsert_posterior``.

        Args:
            user_id: The user's id.
            arm: Arm name.
            posterior: The posterior to store.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        try:
            async with self._sessions.begin() as session:
                row = await session.get(ThetaRow, (user_id, arm))
                payload = posterior.model_dump(mode="json")
                updated_at = posterior.updated_at
                if row is None:
                    session.add(
                        ThetaRow(user_id=user_id, arm=arm, posterior=payload, updated_at=updated_at)
                    )
                else:
                    row.posterior = payload
                    row.updated_at = updated_at
        except Exception as exc:
            logger.exception("upsert_posterior failed")
            raise RepositoryError(f"upsert_posterior failed: {exc}") from exc

    async def insert_trace(self, trace: Trace) -> None:
        """See ``Repository.insert_trace``.

        Args:
            trace: The trace to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        try:
            async with self._sessions.begin() as session:
                session.add(
                    TraceRow(
                        id=trace.id,
                        user_id=trace.user_id,
                        session_id=trace.session_id,
                        turn_index=trace.turn_index,
                        transcript=trace.transcript,
                        decision_kind=trace.decision_kind.value,
                        raw_features=_features_to_json(trace.raw_features),
                        calibrated_features=_features_to_json(trace.calibrated_features),
                        calibration_versions=dict(trace.calibration_versions),
                        gated_arms=list(trace.gated_arms),
                        draws=dict(trace.draws),
                        chosen_arm=trace.chosen_arm,
                        corpus_hash=trace.corpus_hash,
                        response=trace.response,
                        stage_latency_ms=dict(trace.stage_latency_ms),
                        created_at=trace.created_at,
                    )
                )
        except Exception as exc:
            logger.exception("insert_trace failed")
            raise RepositoryError(f"insert_trace failed: {exc}") from exc

    async def update_trace_response(self, trace_id: uuid.UUID, response: str) -> None:
        """See ``Repository.update_trace_response``.

        Args:
            trace_id: The trace to update.
            response: The response text.

        Raises:
            NotFoundError: If the trace does not exist.
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                row = await session.get(TraceRow, trace_id)
                if row is None:
                    raise NotFoundError(f"trace {trace_id} not found")
                row.response = response
        except NotFoundError:
            raise
        except Exception as exc:
            logger.exception("update_trace_response failed")
            raise RepositoryError(f"update_trace_response failed: {exc}") from exc

    async def get_traces(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID | None = None,
        limit: int = 100,
    ) -> list[Trace]:
        """See ``Repository.get_traces``.

        Args:
            user_id: The user's id.
            session_id: Optional session filter.
            limit: Maximum rows returned.

        Returns:
            Matching traces, newest first.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = (
                select(TraceRow)
                .where(TraceRow.user_id == user_id)
                .order_by(TraceRow.created_at.desc())
                .limit(limit)
            )
            if session_id is not None:
                stmt = stmt.where(TraceRow.session_id == session_id)
            async with self._sessions() as session:
                rows = (await session.execute(stmt)).scalars()
                return [self._trace_from_row(row) for row in rows]
        except Exception as exc:
            logger.exception("get_traces failed")
            raise RepositoryError(f"get_traces failed: {exc}") from exc

    async def get_traces_by_ids(self, trace_ids: list[uuid.UUID]) -> list[Trace]:
        """See ``Repository.get_traces_by_ids``.

        Args:
            trace_ids: The traces to fetch.

        Returns:
            Matching traces, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        if not trace_ids:
            return []
        try:
            stmt = (
                select(TraceRow)
                .where(TraceRow.id.in_(trace_ids))
                .order_by(TraceRow.created_at.asc())
            )
            async with self._sessions() as session:
                rows = (await session.execute(stmt)).scalars()
                return [self._trace_from_row(row) for row in rows]
        except Exception as exc:
            logger.exception("get_traces_by_ids failed")
            raise RepositoryError(f"get_traces_by_ids failed: {exc}") from exc

    async def add_signal(self, signal: Signal) -> None:
        """See ``Repository.add_signal``.

        Args:
            signal: The signal to persist.

        Raises:
            RepositoryError: On connection failure or missing trace/user.
        """
        try:
            async with self._sessions.begin() as session:
                session.add(
                    SignalRow(
                        id=signal.id,
                        trace_id=signal.trace_id,
                        user_id=signal.user_id,
                        detector=signal.detector,
                        payload=dict(signal.payload),
                        created_at=signal.created_at,
                    )
                )
        except Exception as exc:
            logger.exception("add_signal failed")
            raise RepositoryError(f"add_signal failed: {exc}") from exc

    async def get_signals(self, trace_id: uuid.UUID) -> list[Signal]:
        """See ``Repository.get_signals``.

        Args:
            trace_id: The trace id.

        Returns:
            Signals for the trace, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = (
                select(SignalRow)
                .where(SignalRow.trace_id == trace_id)
                .order_by(SignalRow.created_at.asc())
            )
            async with self._sessions() as session:
                rows = (await session.execute(stmt)).scalars()
                return [
                    Signal(
                        id=row.id,
                        trace_id=row.trace_id,
                        user_id=row.user_id,
                        detector=row.detector,
                        payload=row.payload,
                        created_at=row.created_at,
                    )
                    for row in rows
                ]
        except Exception as exc:
            logger.exception("get_signals failed")
            raise RepositoryError(f"get_signals failed: {exc}") from exc

    async def get_user_signals(self, user_id: uuid.UUID) -> list[Signal]:
        """See ``Repository.get_user_signals``.

        Args:
            user_id: The user's id.

        Returns:
            The user's signals, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = (
                select(SignalRow)
                .where(SignalRow.user_id == user_id)
                .order_by(SignalRow.created_at.asc())
            )
            async with self._sessions() as session:
                rows = (await session.execute(stmt)).scalars()
                return [
                    Signal(
                        id=row.id,
                        trace_id=row.trace_id,
                        user_id=row.user_id,
                        detector=row.detector,
                        payload=row.payload,
                        created_at=row.created_at,
                    )
                    for row in rows
                ]
        except Exception as exc:
            logger.exception("get_user_signals failed")
            raise RepositoryError(f"get_user_signals failed: {exc}") from exc

    async def replace_digest_facts(self, user_id: uuid.UUID, facts: list[DigestFact]) -> None:
        """See ``Repository.replace_digest_facts``.

        Args:
            user_id: The user's id.
            facts: The full new fact set.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                await session.execute(delete(DigestFactRow).where(DigestFactRow.user_id == user_id))
                session.add_all(
                    DigestFactRow(
                        id=fact.id,
                        user_id=fact.user_id,
                        text=fact.text,
                        embedding=fact.embedding,
                        context_embedding=fact.context_embedding,
                        verifiable_by_tape=fact.verifiable_by_tape,
                        precision_behavioral=fact.precision.behavioral,
                        precision_stated=fact.precision.stated,
                        precision_user_confirmed=fact.precision.user_confirmed,
                        commitment_status=(
                            None if fact.commitment_status is None else fact.commitment_status.value
                        ),
                        disputed=fact.disputed,
                        tension=fact.tension,
                        supporting_trace_ids=[str(tid) for tid in fact.supporting_trace_ids],
                        last_attested_at=fact.last_attested_at,
                        created_at=fact.created_at,
                    )
                    for fact in facts
                )
        except Exception as exc:
            logger.exception("replace_digest_facts failed")
            raise RepositoryError(f"replace_digest_facts failed: {exc}") from exc

    async def get_digest_facts(self, user_id: uuid.UUID) -> list[DigestFact]:
        """See ``Repository.get_digest_facts``.

        Args:
            user_id: The user's id.

        Returns:
            The user's facts.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                rows = (
                    await session.execute(
                        select(DigestFactRow).where(DigestFactRow.user_id == user_id)
                    )
                ).scalars()
                return [
                    DigestFact(
                        id=row.id,
                        user_id=row.user_id,
                        text=row.text,
                        embedding=None if row.embedding is None else list(row.embedding),
                        context_embedding=(
                            None if row.context_embedding is None else list(row.context_embedding)
                        ),
                        verifiable_by_tape=row.verifiable_by_tape,
                        precision=ChannelPrecision(
                            behavioral=row.precision_behavioral,
                            stated=row.precision_stated,
                            user_confirmed=row.precision_user_confirmed,
                        ),
                        commitment_status=(
                            None
                            if row.commitment_status is None
                            else CommitmentStatus(row.commitment_status)
                        ),
                        disputed=row.disputed,
                        tension=row.tension,
                        supporting_trace_ids=[uuid.UUID(tid) for tid in row.supporting_trace_ids],
                        last_attested_at=row.last_attested_at,
                        created_at=row.created_at,
                    )
                    for row in rows
                ]
        except Exception as exc:
            logger.exception("get_digest_facts failed")
            raise RepositoryError(f"get_digest_facts failed: {exc}") from exc

    async def update_digest_fact(self, fact: DigestFact) -> None:
        """See ``Repository.update_digest_fact``.

        Args:
            fact: The fact with its updated fields.

        Raises:
            NotFoundError: If the fact does not exist.
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                row = await session.get(DigestFactRow, fact.id)
                if row is None:
                    raise NotFoundError(f"fact {fact.id} not found")
                row.precision_behavioral = fact.precision.behavioral
                row.precision_stated = fact.precision.stated
                row.precision_user_confirmed = fact.precision.user_confirmed
                row.disputed = fact.disputed
                row.tension = fact.tension
                row.last_attested_at = fact.last_attested_at
        except NotFoundError:
            raise
        except Exception as exc:
            logger.exception("update_digest_fact failed")
            raise RepositoryError(f"update_digest_fact failed: {exc}") from exc

    async def replace_traits(self, user_id: uuid.UUID, traits: list[Trait]) -> None:
        """See ``Repository.replace_traits``.

        Args:
            user_id: The user's id.
            traits: The full new trait set.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                await session.execute(delete(TraitRow).where(TraitRow.user_id == user_id))
                session.add_all(
                    TraitRow(
                        id=trait.id,
                        user_id=trait.user_id,
                        dimension=trait.dimension,
                        base_tendency=trait.base_tendency,
                        exceptions=[exc_.model_dump(mode="json") for exc_ in trait.exceptions],
                        evidence_scope=list(trait.evidence_scope),
                        precision_behavioral=trait.precision.behavioral,
                        precision_stated=trait.precision.stated,
                        precision_user_confirmed=trait.precision.user_confirmed,
                        supporting_fact_ids=[str(fid) for fid in trait.supporting_fact_ids],
                        created_at=trait.created_at,
                    )
                    for trait in traits
                )
        except Exception as exc:
            logger.exception("replace_traits failed")
            raise RepositoryError(f"replace_traits failed: {exc}") from exc

    async def get_traits(self, user_id: uuid.UUID) -> list[Trait]:
        """See ``Repository.get_traits``.

        Args:
            user_id: The user's id.

        Returns:
            The user's traits.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                rows = (
                    await session.execute(select(TraitRow).where(TraitRow.user_id == user_id))
                ).scalars()
                return [
                    Trait(
                        id=row.id,
                        user_id=row.user_id,
                        dimension=row.dimension,
                        base_tendency=row.base_tendency,
                        exceptions=[TraitException(**e) for e in row.exceptions],
                        evidence_scope=list(row.evidence_scope),
                        precision=ChannelPrecision(
                            behavioral=row.precision_behavioral,
                            stated=row.precision_stated,
                            user_confirmed=row.precision_user_confirmed,
                        ),
                        supporting_fact_ids=[uuid.UUID(fid) for fid in row.supporting_fact_ids],
                        created_at=row.created_at,
                    )
                    for row in rows
                ]
        except Exception as exc:
            logger.exception("get_traits failed")
            raise RepositoryError(f"get_traits failed: {exc}") from exc

    async def update_trait(self, trait: Trait) -> None:
        """See ``Repository.update_trait``.

        Args:
            trait: The trait with its updated fields.

        Raises:
            NotFoundError: If the trait does not exist.
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                row = await session.get(TraitRow, trait.id)
                if row is None:
                    raise NotFoundError(f"trait {trait.id} not found")
                row.exceptions = [exc_.model_dump(mode="json") for exc_ in trait.exceptions]
                row.precision_behavioral = trait.precision.behavioral
                row.precision_stated = trait.precision.stated
                row.precision_user_confirmed = trait.precision.user_confirmed
        except NotFoundError:
            raise
        except Exception as exc:
            logger.exception("update_trait failed")
            raise RepositoryError(f"update_trait failed: {exc}") from exc

    async def add_mirror_action(self, action: MirrorAction) -> None:
        """See ``Repository.add_mirror_action``.

        Args:
            action: The action to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        try:
            async with self._sessions.begin() as session:
                session.add(
                    MirrorActionRow(
                        id=action.id,
                        user_id=action.user_id,
                        kind=action.kind.value,
                        fact_text=action.fact_text,
                        fact_embedding=action.fact_embedding,
                        dimension=action.dimension,
                        payload=dict(action.payload),
                        created_at=action.created_at,
                    )
                )
        except Exception as exc:
            logger.exception("add_mirror_action failed")
            raise RepositoryError(f"add_mirror_action failed: {exc}") from exc

    async def get_mirror_actions(self, user_id: uuid.UUID) -> list[MirrorAction]:
        """See ``Repository.get_mirror_actions``.

        Args:
            user_id: The user's id.

        Returns:
            The user's actions, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = (
                select(MirrorActionRow)
                .where(MirrorActionRow.user_id == user_id)
                .order_by(MirrorActionRow.created_at.asc())
            )
            async with self._sessions() as session:
                rows = (await session.execute(stmt)).scalars()
                return [
                    MirrorAction(
                        id=row.id,
                        user_id=row.user_id,
                        kind=MirrorActionKind(row.kind),
                        fact_text=row.fact_text,
                        fact_embedding=(
                            None if row.fact_embedding is None else list(row.fact_embedding)
                        ),
                        dimension=row.dimension,
                        payload=row.payload,
                        created_at=row.created_at,
                    )
                    for row in rows
                ]
        except Exception as exc:
            logger.exception("get_mirror_actions failed")
            raise RepositoryError(f"get_mirror_actions failed: {exc}") from exc

    async def add_mirror_refresh(self, refresh: MirrorRefresh) -> None:
        """See ``Repository.add_mirror_refresh``.

        Args:
            refresh: The run to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        try:
            async with self._sessions.begin() as session:
                session.add(
                    MirrorRefreshRow(
                        id=refresh.id,
                        user_id=refresh.user_id,
                        status=refresh.status.value,
                        started_at=refresh.started_at,
                        finished_at=refresh.finished_at,
                    )
                )
        except Exception as exc:
            logger.exception("add_mirror_refresh failed")
            raise RepositoryError(f"add_mirror_refresh failed: {exc}") from exc

    async def update_mirror_refresh(self, refresh: MirrorRefresh) -> None:
        """See ``Repository.update_mirror_refresh``.

        Args:
            refresh: The run with its final status and ``finished_at``.

        Raises:
            NotFoundError: If the run does not exist.
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                row = await session.get(MirrorRefreshRow, refresh.id)
                if row is None:
                    raise NotFoundError(f"mirror refresh {refresh.id} not found")
                row.status = refresh.status.value
                row.finished_at = refresh.finished_at
        except NotFoundError:
            raise
        except Exception as exc:
            logger.exception("update_mirror_refresh failed")
            raise RepositoryError(f"update_mirror_refresh failed: {exc}") from exc

    async def get_latest_refresh(
        self, user_id: uuid.UUID, status: RefreshStatus | None = None
    ) -> MirrorRefresh | None:
        """See ``Repository.get_latest_refresh``.

        Args:
            user_id: The user's id.
            status: Only consider runs in this state, when given.

        Returns:
            The latest matching run, or ``None``.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = (
                select(MirrorRefreshRow)
                .where(MirrorRefreshRow.user_id == user_id)
                .order_by(MirrorRefreshRow.started_at.desc())
                .limit(1)
            )
            if status is not None:
                stmt = stmt.where(MirrorRefreshRow.status == status.value)
            async with self._sessions() as session:
                row = (await session.execute(stmt)).scalar_one_or_none()
                if row is None:
                    return None
                return MirrorRefresh(
                    id=row.id,
                    user_id=row.user_id,
                    status=RefreshStatus(row.status),
                    started_at=row.started_at,
                    finished_at=row.finished_at,
                )
        except Exception as exc:
            logger.exception("get_latest_refresh failed")
            raise RepositoryError(f"get_latest_refresh failed: {exc}") from exc

    async def list_conversations(
        self, user_id: uuid.UUID, limit: int = 100
    ) -> list[ConversationSummary]:
        """See ``Repository.list_conversations``.

        Args:
            user_id: The user's id.
            limit: Maximum conversations returned.

        Returns:
            One summary per conversation, most recently active first.

        Raises:
            RepositoryError: On connection failure.
        """
        spoken = TraceRow.decision_kind == DecisionKind.UTTERANCE.value
        last_at = func.max(TraceRow.created_at)
        summaries = (
            select(
                TraceRow.session_id,
                func.min(TraceRow.created_at),
                last_at,
                func.count().filter(spoken),
            )
            .where(TraceRow.user_id == user_id)
            .group_by(TraceRow.session_id)
            .order_by(last_at.desc())
            .limit(limit)
        )
        try:
            async with self._sessions() as session:
                rows = (await session.execute(summaries)).all()
                # DISTINCT ON keeps each conversation's earliest spoken row: its title.
                openings = (
                    select(TraceRow.session_id, TraceRow.transcript)
                    .where(
                        TraceRow.user_id == user_id,
                        TraceRow.session_id.in_([row[0] for row in rows]),
                        spoken,
                    )
                    .distinct(TraceRow.session_id)
                    .order_by(TraceRow.session_id, TraceRow.created_at)
                )
                opening = dict((await session.execute(openings)).all())
        except Exception as exc:
            logger.exception("list_conversations failed")
            raise RepositoryError(f"list_conversations failed: {exc}") from exc
        return [
            ConversationSummary(
                session_id=session_id,
                started_at=started_at,
                last_at=newest,
                turns=turns,
                opening=opening.get(session_id, ""),
            )
            for session_id, started_at, newest, turns in rows
        ]

    async def get_latest_trace_time(self, user_id: uuid.UUID) -> datetime | None:
        """See ``Repository.get_latest_trace_time``.

        Args:
            user_id: The user's id.

        Returns:
            The newest trace's ``created_at``, or ``None`` on an empty tape.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = select(func.max(TraceRow.created_at)).where(TraceRow.user_id == user_id)
            async with self._sessions() as session:
                return (await session.execute(stmt)).scalar_one_or_none()
        except Exception as exc:
            logger.exception("get_latest_trace_time failed")
            raise RepositoryError(f"get_latest_trace_time failed: {exc}") from exc

    async def add_narrative(self, narrative: Narrative) -> None:
        """See ``Repository.add_narrative``.

        Args:
            narrative: The narrative to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        try:
            async with self._sessions.begin() as session:
                session.add(
                    NarrativeRow(
                        id=narrative.id,
                        user_id=narrative.user_id,
                        text=narrative.text,
                        cited_trait_ids=[str(tid) for tid in narrative.cited_trait_ids],
                        cited_fact_ids=[str(fid) for fid in narrative.cited_fact_ids],
                        version=narrative.version,
                        created_at=narrative.created_at,
                    )
                )
        except Exception as exc:
            logger.exception("add_narrative failed")
            raise RepositoryError(f"add_narrative failed: {exc}") from exc

    async def get_latest_narrative(self, user_id: uuid.UUID) -> Narrative | None:
        """See ``Repository.get_latest_narrative``.

        Args:
            user_id: The user's id.

        Returns:
            The highest-version narrative, or ``None``.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            stmt = (
                select(NarrativeRow)
                .where(NarrativeRow.user_id == user_id)
                .order_by(NarrativeRow.version.desc())
                .limit(1)
            )
            async with self._sessions() as session:
                row = (await session.execute(stmt)).scalars().first()
                if row is None:
                    return None
                return Narrative(
                    id=row.id,
                    user_id=row.user_id,
                    text=row.text,
                    cited_trait_ids=[uuid.UUID(tid) for tid in row.cited_trait_ids],
                    cited_fact_ids=[uuid.UUID(fid) for fid in row.cited_fact_ids],
                    version=row.version,
                    created_at=row.created_at,
                )
        except Exception as exc:
            logger.exception("get_latest_narrative failed")
            raise RepositoryError(f"get_latest_narrative failed: {exc}") from exc

    async def upsert_detector_reliability(self, entry: DetectorReliability) -> None:
        """See ``Repository.upsert_detector_reliability``.

        Args:
            entry: The reliability entry.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions.begin() as session:
                row = await session.get(DetectorReliabilityRow, entry.detector)
                if row is None:
                    session.add(
                        DetectorReliabilityRow(
                            detector=entry.detector,
                            reliability=entry.reliability,
                            updated_at=entry.updated_at,
                        )
                    )
                else:
                    row.reliability = entry.reliability
                    row.updated_at = entry.updated_at
        except Exception as exc:
            logger.exception("upsert_detector_reliability failed")
            raise RepositoryError(f"upsert_detector_reliability failed: {exc}") from exc

    async def get_detector_reliabilities(self) -> dict[str, DetectorReliability]:
        """See ``Repository.get_detector_reliabilities``.

        Returns:
            Mapping of detector name to its reliability entry.

        Raises:
            RepositoryError: On connection failure.
        """
        try:
            async with self._sessions() as session:
                rows = (await session.execute(select(DetectorReliabilityRow))).scalars()
                return {
                    row.detector: DetectorReliability(
                        detector=row.detector,
                        reliability=row.reliability,
                        updated_at=row.updated_at,
                    )
                    for row in rows
                }
        except Exception as exc:
            logger.exception("get_detector_reliabilities failed")
            raise RepositoryError(f"get_detector_reliabilities failed: {exc}") from exc

    @staticmethod
    def _trace_from_row(row: TraceRow) -> Trace:
        """Convert a trace ORM row to its domain model.

        Args:
            row: The ORM row.

        Returns:
            The equivalent ``Trace``.

        Raises:
            pydantic.ValidationError: If stored JSONB doesn't match the model.
        """
        return Trace(
            id=row.id,
            user_id=row.user_id,
            session_id=row.session_id,
            turn_index=row.turn_index,
            transcript=row.transcript,
            decision_kind=row.decision_kind,
            raw_features=_features_from_json(row.raw_features),
            calibrated_features=_features_from_json(row.calibrated_features),
            calibration_versions=dict(row.calibration_versions),
            gated_arms=list(row.gated_arms),
            draws=dict(row.draws),
            chosen_arm=row.chosen_arm,
            corpus_hash=row.corpus_hash,
            response=row.response,
            stage_latency_ms=dict(row.stage_latency_ms),
            created_at=row.created_at,
        )
