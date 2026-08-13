"""N6 Thompson-sampling contextual bandit over the constitution-feasible arm set.

Hand-rolled numpy Bayesian linear model per arm: theta_a ~ N(mean, cov) over a
fixed feature map phi(x). One posterior sample per feasible arm, highest draw
wins. Gated-out arms are never sampled, so they are impossible to choose.

Exploration clamps: a probability floor guarantees every feasible arm keeps a
minimum chance of being tried, and sampling collapses to the posterior mean on
high-stakes turns (exploit only — errors are expensive there).

Posteriors persist per user through the repository (``theta`` outside any
context window); new users start from a population prior.
"""

import asyncio
import logging
import uuid
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError, bandit_settings
from kairos.decision.gate import GateContext, feasible_arms, gate_settings
from kairos.models import ARMS, ArmPosterior, FeatureValue
from kairos.repository import Repository
from kairos.sensei import load_corpus

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")

# Canonical phi feature order (N4 reader names). Fixed so persisted posterior
# dimensions stay stable; missing features contribute 0 (the neutral prior).
PHI_FEATURE_NAMES: tuple[str, ...] = (
    "stakes",
    "u_evidence",
    "u_facts",
    "u_traits",
    "rephrase_rate",
    "response_latency",
    "turn_completion",
    "completion_trend",
    "incomplete_pauses",
    "longest_mid_turn_pause",
    "loudness_mean",
    "loudness_variance",
    "terminal_loudness_slope",
    "voiced_ratio",
)

# Bias term + one weight per named feature.
PHI_DIM = 1 + len(PHI_FEATURE_NAMES)


class BanditError(Exception):
    """Base error for the bandit module."""


class BanditInputError(BanditError):
    """Raised when the bandit is invoked with unusable inputs."""


class PosteriorShapeError(BanditError):
    """Raised when a posterior's mean/covariance cannot form a valid Gaussian."""


class BanditPriorSettings(BaseSettings):
    """Operationally tunable prior/noise knobs for the Bayesian linear model."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    prior_variance: float = Field(1.0, validation_alias="BANDIT_PRIOR_VARIANCE")
    noise_variance: float = Field(0.25, validation_alias="BANDIT_NOISE_VARIANCE")


@lru_cache
def bandit_prior_settings() -> BanditPriorSettings:
    """Load and cache the bandit prior settings.

    Returns:
        Validated prior settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return BanditPriorSettings()
    except Exception as exc:
        logger.exception("bandit prior settings failed validation")
        raise ConfigError(f"bandit prior settings invalid: {exc}") from exc


class ArmChoice(BaseModel):
    """The bandit's decision for one turn.

    Attributes:
        chosen_arm: The winning arm.
        gated_arms: The constitution-feasible arm set the draw ran over
            (same semantics as ``Trace.gated_arms``).
        draws: Feasible arm -> its Thompson draw. Gated-out arms never appear.
        posterior_snapshot: Optional copy of the posteriors used for the draw,
            for tracing/debugging.
    """

    model_config = ConfigDict(frozen=True)

    chosen_arm: str
    gated_arms: list[str]
    draws: dict[str, float]
    posterior_snapshot: dict[str, ArmPosterior] | None = None


def phi(features: dict[str, FeatureValue]) -> np.ndarray:
    """Build the feature map phi(x) for one turn.

    Each named feature contributes ``value * reliability`` — a low-reliability
    reading shrinks toward the neutral 0 rather than being trusted uniformly.

    Args:
        features: Calibrated feature vector from the readers.

    Returns:
        Vector of shape ``(PHI_DIM,)``: bias 1.0 followed by one entry per
        name in :data:`PHI_FEATURE_NAMES` (0.0 when absent).

    Raises:
        BanditInputError: If a feature carries a non-finite value or
            reliability (wraps the numpy finiteness check).
    """
    vector = np.zeros(PHI_DIM)
    vector[0] = 1.0
    for i, name in enumerate(PHI_FEATURE_NAMES, start=1):
        reading = features.get(name)
        if reading is not None:
            vector[i] = reading.value * reading.reliability
    if not np.all(np.isfinite(vector)):
        raise BanditInputError(f"non-finite feature values in phi: {features}")
    return vector


def population_prior() -> ArmPosterior:
    """Build the population prior posterior for a new user/arm.

    Zero mean (no arm favored before evidence) with isotropic covariance from
    settings — wide bars, so new users explore.

    Returns:
        A fresh :class:`kairos.models.ArmPosterior` at the population prior.

    Raises:
        ConfigError: If bandit prior settings fail validation.
    """
    variance = bandit_prior_settings().prior_variance
    return ArmPosterior(
        mean=[0.0] * PHI_DIM,
        covariance=(variance * np.eye(PHI_DIM)).tolist(),
        observation_count=0,
    )


def _as_gaussian(posterior: ArmPosterior) -> tuple[np.ndarray, np.ndarray]:
    """Convert a stored posterior into numpy mean/covariance arrays.

    A dimension mismatch (feature map changed since the row was written) falls
    back to the population prior rather than crashing the decide path.

    Args:
        posterior: The stored posterior.

    Returns:
        Tuple of mean ``(PHI_DIM,)`` and covariance ``(PHI_DIM, PHI_DIM)``.

    Raises:
        PosteriorShapeError: If the covariance is not square or otherwise
            malformed (wraps ``numpy`` shape/``linalg`` errors).
    """
    mean = np.asarray(posterior.mean, dtype=float)
    cov = np.asarray(posterior.covariance, dtype=float)
    if mean.shape != (PHI_DIM,) or cov.shape != (PHI_DIM, PHI_DIM):
        logger.warning(
            "posterior dims %s/%s do not match PHI_DIM=%d; resetting to prior",
            mean.shape,
            cov.shape,
            PHI_DIM,
        )
        prior = population_prior()
        return np.asarray(prior.mean), np.asarray(prior.covariance)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))):
        raise PosteriorShapeError("posterior contains non-finite entries")
    return mean, cov


def _sample_theta(mean: np.ndarray, cov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one theta sample from N(mean, cov) via Cholesky.

    Args:
        mean: Posterior mean, shape ``(PHI_DIM,)``.
        cov: Posterior covariance, shape ``(PHI_DIM, PHI_DIM)``.
        rng: Seeded numpy generator (determinism for tests).

    Returns:
        One sample of theta, shape ``(PHI_DIM,)``.

    Raises:
        PosteriorShapeError: If the covariance is not positive definite even
            after jitter (wraps ``numpy.linalg.LinAlgError``).
    """
    try:
        # Tiny jitter keeps Cholesky stable once posteriors get very tight.
        chol = np.linalg.cholesky(cov + 1e-9 * np.eye(PHI_DIM))
    except np.linalg.LinAlgError as exc:
        logger.exception("covariance not positive definite")
        raise PosteriorShapeError(f"covariance not positive definite: {exc}") from exc
    return mean + chol @ rng.standard_normal(PHI_DIM)


def update_posterior(
    posterior: ArmPosterior, features: dict[str, FeatureValue], reward: float
) -> ArmPosterior:
    """Bayesian linear-regression update of one arm's posterior with one outcome.

    Standard conjugate update with known noise variance sigma^2:
    precision' = precision + phi phi^T / sigma^2, then the mean re-solves
    against the accumulated evidence. Bars shrink on evidence only, never time.

    Args:
        posterior: The current posterior.
        features: The turn's feature vector (defines phi at the observation).
        reward: The judged outcome for the arm on this turn.

    Returns:
        The updated posterior (new object; the input is not mutated).

    Raises:
        PosteriorShapeError: If the stored covariance cannot be inverted
            (wraps ``numpy.linalg.LinAlgError``).
        BanditInputError: If features are non-finite.
        ConfigError: If bandit prior settings fail validation.
    """
    x = phi(features)
    mean, cov = _as_gaussian(posterior)
    noise = bandit_prior_settings().noise_variance
    try:
        precision = np.linalg.inv(cov)
        new_precision = precision + np.outer(x, x) / noise
        new_cov = np.linalg.inv(new_precision)
        new_mean = new_cov @ (precision @ mean + x * reward / noise)
    except np.linalg.LinAlgError as exc:
        logger.exception("posterior update failed to invert covariance")
        raise PosteriorShapeError(f"singular covariance in update: {exc}") from exc
    return ArmPosterior(
        mean=new_mean.tolist(),
        covariance=new_cov.tolist(),
        observation_count=posterior.observation_count + 1,
    )


async def record_outcome(
    user_id: uuid.UUID,
    arm: str,
    features: dict[str, FeatureValue],
    reward: float,
    repo: Repository,
) -> ArmPosterior:
    """Fold one judged outcome into an arm's persisted posterior.

    Args:
        user_id: The user whose theta is being updated.
        arm: The arm that was performed.
        features: The turn's feature vector at decision time.
        reward: The judged outcome.
        repo: The repository holding theta.

    Returns:
        The updated, persisted posterior.

    Raises:
        kairos.repository.RepositoryError: On connection failure or missing user.
        PosteriorShapeError: If the stored posterior is malformed.
        BanditInputError: If features are non-finite.
    """
    stored = await repo.get_posteriors(user_id)
    current = stored.get(arm, population_prior())
    updated = update_posterior(current, features, reward)
    await repo.upsert_posterior(user_id, arm, updated)
    return updated


def _pick_winner(draws: dict[str, float], rng: np.random.Generator) -> str:
    """Choose the highest draw, breaking exact ties at random.

    ``max`` on a nine-way tie of zeros always returns the first arm in the
    dict — which is ``comply`` — and that made every degraded turn look like a
    real preference for complying. A fair coin among the tied arms keeps the
    failure visible as noise rather than a fake policy.

    Args:
        draws: Score per feasible arm.
        rng: Generator used to break ties.

    Returns:
        The winning arm name.

    Raises:
        ValueError: If ``draws`` is empty.
    """
    if not draws:
        raise ValueError("cannot pick a winner from an empty draw set")
    best = max(draws.values())
    tied = [arm for arm, value in draws.items() if value == best]
    if len(tied) == 1:
        return tied[0]
    return tied[int(rng.integers(len(tied)))]


def _resolve_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    """Resolve the generator to sample with.

    Args:
        rng: An injectable generator; wins when provided.
        seed: Seed for a fresh generator when ``rng`` is absent.

    Returns:
        A numpy generator (fresh and unseeded if both args are ``None``).

    Raises:
        TypeError: If ``seed`` is not an int-like value numpy accepts.
    """
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


async def choose_arm(
    user_id: uuid.UUID,
    features: dict[str, FeatureValue],
    context: GateContext,
    repo: Repository,
    *,
    constitution_text: str | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    include_snapshot: bool = False,
    candidate_arms: tuple[str, ...] = ARMS,
) -> ArmChoice:
    """Gate, then Thompson-sample an arm for one turn.

    The gate runs first; only feasible arms are sampled, so a gated-out arm
    can never appear in ``draws`` or win. On high-stakes turns sampling
    collapses to the posterior mean and the exploration floor is disabled
    (exploit only). Otherwise, with probability ``exploration_floor`` per
    non-winning feasible arm, a uniform-random feasible arm is forced.

    Args:
        user_id: The user whose theta loads the dice.
        features: Calibrated feature vector from the readers.
        context: Gate context for this turn.
        repo: The repository holding theta.
        constitution_text: Loaded constitution markdown; when ``None`` the
            sensei corpus is loaded off-thread (never blocks the event loop).
        rng: Injectable numpy generator for deterministic tests.
        seed: Seed for a fresh generator when ``rng`` is absent.
        include_snapshot: Attach the posteriors used to the result.
        candidate_arms: Decision-kind-specific arms eligible for the draw.

    Returns:
        The :class:`ArmChoice` for this turn.

    Raises:
        kairos.decision.gate.GateError: If gating fails (empty constitution).
        BanditInputError: If features are non-finite.
        PosteriorShapeError: If a stored posterior is malformed.
        kairos.repository.RepositoryError: On theta read failure.
        kairos.sensei.SenseiError: If the corpus must be loaded and is missing.
    """
    if constitution_text is None:
        constitution_text = (await asyncio.to_thread(load_corpus)).constitution

    feasible = feasible_arms(context, constitution_text, candidate_arms=candidate_arms)
    generator = _resolve_rng(rng, seed)
    x = phi(features)

    stored = await repo.get_posteriors(user_id)
    posteriors = {arm: stored.get(arm, population_prior()) for arm in feasible}

    high_stakes = context.stakes >= gate_settings().high_stakes_threshold
    draws: dict[str, float] = {}
    for arm in feasible:
        mean, cov = _as_gaussian(posteriors[arm])
        theta = mean if high_stakes else _sample_theta(mean, cov, generator)
        draws[arm] = float(x @ theta)

    chosen = _pick_winner(draws, generator)

    # Probability floor: every feasible arm keeps a minimum chance of being
    # tried — but never on high-stakes turns, where errors are expensive.
    floor = bandit_settings().exploration_floor
    others = [arm for arm in feasible if arm != chosen]
    if not high_stakes and others and generator.random() < floor * len(others):
        chosen = others[int(generator.integers(len(others)))]
        logger.info("exploration floor forced arm %r for user %s", chosen, user_id)

    return ArmChoice(
        chosen_arm=chosen,
        gated_arms=feasible,
        draws=draws,
        posterior_snapshot=posteriors if include_snapshot else None,
    )
