"""N6 acceptance check: gate + Thompson bandit.

Run:

    cd api && uv run python scripts/verify_gate_bandit.py

Proves three things:
    1. Determinism: the same seed and inputs always produce the same arm.
    2. Gating: a constitution-gated arm never appears in draws, over many
       seeds, including under the exploration floor.
    3. Persistence: theta round-trips through the repository (the dev
       Postgres when reachable; otherwise an in-memory fake implementing the
       ``Repository`` protocol, noted in the output).
"""

import asyncio
import logging
import sys
import uuid

import numpy as np

from kairos.decision.bandit import (
    ArmChoice,
    choose_arm,
    population_prior,
    record_outcome,
)
from kairos.decision.gate import GateContext, feasible_arms
from kairos.logging_conf import setup_logging
from kairos.models import ArmPosterior, FeatureValue, User
from kairos.sensei import load_corpus

logger = logging.getLogger(__name__)

_N_SAMPLES = 500


class VerificationError(Exception):
    """Raised when an acceptance condition does not hold."""


class FakeRepository:
    """In-memory stand-in satisfying the slice of ``Repository`` the bandit uses."""

    def __init__(self) -> None:
        """Initialize empty in-memory stores.

        Returns:
            None.

        Raises:
            MemoryError: Effectively never.
        """
        self._users: dict[uuid.UUID, User] = {}
        self._posteriors: dict[uuid.UUID, dict[str, ArmPosterior]] = {}

    async def add_user(self, user: User) -> None:
        """Store a user in memory.

        Args:
            user: The user to store.

        Raises:
            KeyError: Effectively never (plain dict insert).
        """
        self._users[user.id] = user

    async def get_posteriors(self, user_id: uuid.UUID) -> dict[str, ArmPosterior]:
        """Fetch all stored posteriors for a user.

        Args:
            user_id: The user's id.

        Returns:
            Mapping of arm name to posterior; empty if none stored yet.

        Raises:
            KeyError: Effectively never (``dict.get`` with default).
        """
        return dict(self._posteriors.get(user_id, {}))

    async def upsert_posterior(self, user_id: uuid.UUID, arm: str, posterior: ArmPosterior) -> None:
        """Insert or update one arm's posterior for a user.

        Args:
            user_id: The user's id.
            arm: Arm name.
            posterior: The posterior to store.

        Raises:
            KeyError: Effectively never (setdefault handles missing users).
        """
        self._posteriors.setdefault(user_id, {})[arm] = posterior


def _check(label: str, condition: bool) -> None:
    """Assert one acceptance condition.

    Args:
        label: Human-readable name of the check.
        condition: The condition that must hold.

    Raises:
        VerificationError: If the condition is false.
    """
    if not condition:
        raise VerificationError(f"acceptance failed: {label}")
    logger.info("ok: %s", label)


async def _build_repo() -> tuple[object, object | None, User]:
    """Connect to the dev Postgres, falling back to the in-memory fake.

    Returns:
        Tuple of (repository, engine-or-None, scratch user already persisted).
        ``engine`` is ``None`` when the fake is in use.

    Raises:
        VerificationError: Effectively never; connection failures fall back.
    """
    user = User()
    try:
        from kairos.db.engine import build_engine, build_session_factory
        from kairos.repository import PostgresRepository

        engine = build_engine()
        repo = PostgresRepository(build_session_factory(engine))
        await repo.add_user(user)
        logger.info("using dev Postgres for persistence check")
        return repo, engine, user
    except Exception:
        logger.exception("dev database unreachable; falling back to in-memory fake")
        fake = FakeRepository()
        await fake.add_user(user)
        logger.info("NOTE: persistence check ran against the in-memory fake repository")
        return fake, None, user


def _features(stakes: float) -> dict[str, FeatureValue]:
    """Build a representative calibrated feature vector.

    Args:
        stakes: The stakes reading in [0, 1].

    Returns:
        Feature name -> (value, reliability) pairs.

    Raises:
        pydantic.ValidationError: If a value is non-numeric (never here).
    """
    return {
        "stakes": FeatureValue(value=stakes, reliability=0.9),
        "u_evidence": FeatureValue(value=0.4, reliability=1.0),
        "rephrase_rate": FeatureValue(value=0.2, reliability=0.8),
    }


async def _verify_determinism(repo: object, user: User, constitution: str) -> None:
    """Check 1: identical seed + inputs -> identical choice and draws.

    Args:
        repo: Repository (real or fake).
        user: Scratch user.
        constitution: Loaded constitution text.

    Raises:
        VerificationError: If two seeded runs disagree.
    """
    context = GateContext(stakes=0.5)

    async def one(seed: int) -> ArmChoice:
        return await choose_arm(
            user.id, _features(0.5), context, repo, constitution_text=constitution, seed=seed
        )

    first, second, different_seed = await one(42), await one(42), await one(7)
    _check(
        "seeded determinism: same seed -> same arm and draws",
        first.chosen_arm == second.chosen_arm and first.draws == second.draws,
    )
    logger.info(
        "seed 42 chose %r; seed 7 chose %r (draws differ: %s)",
        first.chosen_arm,
        different_seed.chosen_arm,
        first.draws != different_seed.draws,
    )


async def _verify_gating(repo: object, user: User, constitution: str) -> None:
    """Check 2: constitution-gated arms never appear in draws across many samples.

    Args:
        repo: Repository (real or fake).
        user: Scratch user.
        constitution: Loaded constitution text.

    Raises:
        VerificationError: If a gated arm ever appears in draws or wins.
    """
    # High stakes + broken commitment gates comply; closed matter gates push_back.
    context = GateContext(stakes=1.0, broken_commitment=True, challenge_rejected=True)
    feasible = feasible_arms(context, constitution)
    _check(
        "gate removes comply and push_back for this context",
        "comply" not in feasible and "push_back" not in feasible,
    )

    seen: set[str] = set()
    for seed in range(_N_SAMPLES):
        choice = await choose_arm(
            user.id, _features(1.0), context, repo, constitution_text=constitution, seed=seed
        )
        seen.update(choice.draws)
        seen.add(choice.chosen_arm)
    _check(
        f"gated arms absent from draws across {_N_SAMPLES} samples",
        "comply" not in seen and "push_back" not in seen,
    )

    # Low-stakes samples exercise the exploration-floor path too.
    context_low = GateContext(stakes=0.0, has_stated_history=False)
    seen_low = {
        arm
        for seed in range(_N_SAMPLES)
        for arm in (
            await choose_arm(
                user.id,
                _features(0.0),
                context_low,
                repo,
                constitution_text=constitution,
                seed=seed,
            )
        ).draws
    }
    _check(
        "ungrounded challenge arms absent under exploration floor",
        "push_back" not in seen_low and "socratic" not in seen_low,
    )


async def _verify_persistence(repo: object, user: User) -> None:
    """Check 3: theta persists via the repository across reads.

    Args:
        repo: Repository (real or fake).
        user: Scratch user.

    Raises:
        VerificationError: If the updated posterior does not round-trip.
    """
    prior = population_prior()
    updated = await record_outcome(user.id, "clarify", _features(0.5), reward=1.0, repo=repo)
    updated = await record_outcome(user.id, "clarify", _features(0.5), reward=1.0, repo=repo)

    fetched = await repo.get_posteriors(user.id)
    stored = fetched.get("clarify")
    _check(
        "theta persists: read-back matches last update",
        stored is not None
        and stored.observation_count == 2
        and np.allclose(stored.mean, updated.mean)
        and np.allclose(stored.covariance, updated.covariance),
    )
    _check(
        "posterior moved off the population prior and bars shrank",
        stored is not None
        and not np.allclose(stored.mean, prior.mean)
        and np.trace(np.asarray(stored.covariance)) < np.trace(np.asarray(prior.covariance)),
    )


async def main() -> None:
    """Run all three N6 acceptance checks and clean up.

    Raises:
        VerificationError: If any acceptance condition fails.
        kairos.sensei.SenseiError: If the corpus cannot load.
    """
    constitution = load_corpus().constitution
    repo, engine, user = await _build_repo()

    try:
        await _verify_determinism(repo, user, constitution)
        await _verify_gating(repo, user, constitution)
        await _verify_persistence(repo, user)
        logger.info("all N6 acceptance checks passed")
    finally:
        if engine is not None:
            from sqlalchemy import delete

            from kairos.db.engine import build_session_factory
            from kairos.db.orm import ThetaRow, UserRow

            async with build_session_factory(engine).begin() as session:
                await session.execute(delete(ThetaRow).where(ThetaRow.user_id == user.id))
                await session.execute(delete(UserRow).where(UserRow.id == user.id))
            await engine.dispose()


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("verification failed")
        sys.exit(1)
