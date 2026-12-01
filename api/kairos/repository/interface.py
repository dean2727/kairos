"""The repository protocol every store implementation satisfies.

Everything above this layer traffics exclusively in Pydantic domain models;
swapping Postgres for anything else means implementing this protocol and
nothing more.
"""

import uuid
from datetime import datetime
from typing import Protocol

from kairos.models import (
    ArmPosterior,
    ConversationSummary,
    DetectorReliability,
    DigestFact,
    MirrorAction,
    MirrorRefresh,
    Narrative,
    RefreshStatus,
    Signal,
    Trace,
    Trait,
    User,
)


class RepositoryError(Exception):
    """Base error for repository operations."""


class NotFoundError(RepositoryError):
    """Raised when a requested entity does not exist."""


class Repository(Protocol):
    """Data-access contract for all Kairos entities."""

    async def add_user(self, user: User) -> None:
        """Persist a new user.

        Args:
            user: The user to persist.

        Raises:
            RepositoryError: On connection failure or duplicate id
                (wraps ``sqlalchemy.exc.IntegrityError``).
        """
        ...

    async def get_user(self, user_id: uuid.UUID) -> User | None:
        """Fetch a user by id.

        Args:
            user_id: The user's id.

        Returns:
            The user, or ``None`` if absent.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_user_by_google_sub(self, google_sub: str) -> User | None:
        """Fetch a user by their Google subject claim.

        Args:
            google_sub: Google's stable ``sub`` for the account.

        Returns:
            The user, or ``None`` if no account is linked to that subject.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def list_users(self) -> list[User]:
        """Fetch every user (the nightly digest iterates over all of them).

        Returns:
            All users, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_posteriors(self, user_id: uuid.UUID) -> dict[str, ArmPosterior]:
        """Fetch all arm posteriors for a user.

        Args:
            user_id: The user's id.

        Returns:
            Mapping of arm name to posterior; empty if none stored yet.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def upsert_posterior(self, user_id: uuid.UUID, arm: str, posterior: ArmPosterior) -> None:
        """Insert or update one arm's posterior for a user.

        Args:
            user_id: The user's id.
            arm: Arm name.
            posterior: The posterior to store.

        Raises:
            RepositoryError: On connection failure or missing user
                (wraps ``sqlalchemy.exc.IntegrityError``).
        """
        ...

    async def insert_trace(self, trace: Trace) -> None:
        """Persist a trace row.

        Args:
            trace: The trace to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        ...

    async def update_trace_response(self, trace_id: uuid.UUID, response: str) -> None:
        """Attach the model's response to an existing trace.

        Args:
            trace_id: The trace to update.
            response: The response text.

        Raises:
            NotFoundError: If the trace does not exist.
            RepositoryError: On connection failure.
        """
        ...

    async def get_traces(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID | None = None,
        limit: int = 100,
    ) -> list[Trace]:
        """Fetch traces for a user, newest first.

        Args:
            user_id: The user's id.
            session_id: Optional session filter.
            limit: Maximum rows returned.

        Returns:
            Matching traces, newest first.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_traces_by_ids(self, trace_ids: list[uuid.UUID]) -> list[Trace]:
        """Fetch specific traces (the Mirror's show-me-the-tape click-through).

        Args:
            trace_ids: The traces to fetch.

        Returns:
            Matching traces, oldest first; missing ids are silently absent.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def add_signal(self, signal: Signal) -> None:
        """Persist a behavioral signal.

        Args:
            signal: The signal to persist.

        Raises:
            RepositoryError: On connection failure or missing trace/user.
        """
        ...

    async def get_signals(self, trace_id: uuid.UUID) -> list[Signal]:
        """Fetch all signals attached to a trace.

        Args:
            trace_id: The trace id.

        Returns:
            Signals for the trace, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_user_signals(self, user_id: uuid.UUID) -> list[Signal]:
        """Fetch every signal for a user in one query (nightly re-derivation).

        Args:
            user_id: The user's id.

        Returns:
            The user's signals, oldest first.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def replace_digest_facts(self, user_id: uuid.UUID, facts: list[DigestFact]) -> None:
        """Atomically replace a user's digest facts (nightly re-derivation).

        Facts are re-derived from the verbatim tape from scratch, so the write
        semantic is replace-all, never edit-in-place (standing rule 4).

        Args:
            user_id: The user's id.
            facts: The full new fact set.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_digest_facts(self, user_id: uuid.UUID) -> list[DigestFact]:
        """Fetch all digest facts for a user.

        Args:
            user_id: The user's id.

        Returns:
            The user's facts.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def update_digest_fact(self, fact: DigestFact) -> None:
        """Rewrite one fact in place (a Mirror confirm/contest between digests).

        Args:
            fact: The fact with its updated fields.

        Raises:
            NotFoundError: If the fact does not exist.
            RepositoryError: On connection failure.
        """
        ...

    async def replace_traits(self, user_id: uuid.UUID, traits: list[Trait]) -> None:
        """Atomically replace a user's traits (re-derived from facts).

        Args:
            user_id: The user's id.
            traits: The full new trait set.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_traits(self, user_id: uuid.UUID) -> list[Trait]:
        """Fetch all traits for a user.

        Args:
            user_id: The user's id.

        Returns:
            The user's traits.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def update_trait(self, trait: Trait) -> None:
        """Rewrite one trait in place (a Mirror annotation between digests).

        Args:
            trait: The trait with its updated fields.

        Raises:
            NotFoundError: If the trait does not exist.
            RepositoryError: On connection failure.
        """
        ...

    async def add_mirror_action(self, action: MirrorAction) -> None:
        """Append one Mirror edit to the replay log.

        Args:
            action: The action to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        ...

    async def get_mirror_actions(self, user_id: uuid.UUID) -> list[MirrorAction]:
        """Fetch a user's Mirror edits, oldest first (replay order).

        Args:
            user_id: The user's id.

        Returns:
            The user's actions in the order they were made.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def add_mirror_refresh(self, refresh: MirrorRefresh) -> None:
        """Record the start of one digest run.

        Args:
            refresh: The run to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        ...

    async def update_mirror_refresh(self, refresh: MirrorRefresh) -> None:
        """Record how a digest run ended (status and finish time).

        Args:
            refresh: The run with its final status and ``finished_at``.

        Raises:
            NotFoundError: If the run does not exist.
            RepositoryError: On connection failure.
        """
        ...

    async def get_latest_refresh(
        self, user_id: uuid.UUID, status: RefreshStatus | None = None
    ) -> MirrorRefresh | None:
        """Fetch a user's most recently started digest run.

        Args:
            user_id: The user's id.
            status: Only consider runs in this state, when given.

        Returns:
            The latest matching run, or ``None`` if there has never been one.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def list_conversations(
        self, user_id: uuid.UUID, limit: int = 100
    ) -> list[ConversationSummary]:
        """List a user's conversations, most recently active first.

        Args:
            user_id: The user's id.
            limit: Maximum conversations returned.

        Returns:
            One summary per conversation that has at least one row.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_latest_trace_time(self, user_id: uuid.UUID) -> datetime | None:
        """When the user's tape last grew (their newest trace's creation time).

        Args:
            user_id: The user's id.

        Returns:
            The newest trace's ``created_at``, or ``None`` on an empty tape.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def add_narrative(self, narrative: Narrative) -> None:
        """Persist a new narrative version.

        Args:
            narrative: The narrative to persist.

        Raises:
            RepositoryError: On connection failure or missing user.
        """
        ...

    async def get_latest_narrative(self, user_id: uuid.UUID) -> Narrative | None:
        """Fetch the newest narrative for a user.

        Args:
            user_id: The user's id.

        Returns:
            The highest-version narrative, or ``None`` if absent.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def upsert_detector_reliability(self, entry: DetectorReliability) -> None:
        """Insert or update a detector's reliability score.

        Args:
            entry: The reliability entry.

        Raises:
            RepositoryError: On connection failure.
        """
        ...

    async def get_detector_reliabilities(self) -> dict[str, DetectorReliability]:
        """Fetch all detector reliability scores.

        Returns:
            Mapping of detector name to its reliability entry.

        Raises:
            RepositoryError: On connection failure.
        """
        ...
