"""N6 constitution gate: hard, rule-based arm filtering before any scoring.

The gate turns constitutional constraints into a feasible arm set. It is
evaluated before the bandit ever sees a score, so anything the constitution
forbids is not merely down-weighted — it is impossible to draw (values as
constraints, never terms in the reward).

Each rule is anchored to a heading in ``api/sensei/constitution.md``; a rule
whose anchor is absent from the loaded constitution text is skipped, so the
human-edited corpus stays the source of truth for which gates are active.
"""

import logging
from collections.abc import Callable
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError
from kairos.models import ARMS, HOLD_SILENCE

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")

# Stakes reader encodes trivial/moderate/high as 0.0/0.5/1.0; the fallback
# threshold sits between moderate and high so only "high" trips stakes gates.
_DEFAULT_HIGH_STAKES_THRESHOLD = 0.75


class GateError(Exception):
    """Base error for the constitution gate module."""


class GateInputError(GateError):
    """Raised when the gate is invoked with unusable inputs (e.g. empty constitution)."""


class EmptyFeasibleSetError(GateError):
    """Raised if gating would leave no feasible arm (must never happen: see rule 4)."""


class GateSettings(BaseSettings):
    """Operationally tunable gate knobs."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    high_stakes_threshold: float = Field(
        _DEFAULT_HIGH_STAKES_THRESHOLD, validation_alias="HIGH_STAKES_THRESHOLD"
    )


@lru_cache
def gate_settings() -> GateSettings:
    """Load and cache gate settings.

    Returns:
        Validated gate settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return GateSettings()
    except Exception as exc:
        logger.exception("gate settings failed validation")
        raise ConfigError(f"gate settings invalid: {exc}") from exc


class GateContext(BaseModel):
    """Everything the gate may inspect for one turn.

    Attributes:
        stakes: Calibrated stakes reading in [0, 1] (trivial 0 -> high 1).
        broken_commitment: A commitment from the user's stated history is
            currently broken on this turn's topic.
        has_stated_history: The relationship record contains something (goal,
            commitment, pattern) a challenge could be grounded in.
        challenge_rejected: The user already heard this challenge and chose
            otherwise — the matter is closed.
        can_hold_silence: Kairos ends this session's turns, and the person
            said something since the last hold ran out. Only then can staying
            quiet give them room rather than leave them waiting.
    """

    model_config = ConfigDict(frozen=True)

    stakes: float = 0.0
    broken_commitment: bool = False
    has_stated_history: bool = True
    challenge_rejected: bool = False
    can_hold_silence: bool = False


class _GateRule(BaseModel):
    """One hard rule: an anchor into the constitution plus the arms it removes."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    anchor: str
    forbidden_arms: tuple[str, ...]
    applies: Callable[[GateContext, float], bool]


def _flattery_shaped_comply(context: GateContext, threshold: float) -> bool:
    """Detect the flattery-shaped comply condition (constitution rule 1).

    Complying while a commitment lies broken on a high-stakes turn is unearned
    approval wearing a helpful face.

    Args:
        context: The turn's gate context.
        threshold: Stakes value at or above which a turn counts as high-stakes.

    Returns:
        True if comply must be gated out.

    Raises:
        TypeError: If context fields are not the declared types (effectively
            never; Pydantic validates at construction).
    """
    return context.stakes >= threshold and context.broken_commitment


def _ungrounded_challenge(context: GateContext, threshold: float) -> bool:
    """Detect a challenge with no stated history to ground it (constitution rule 3).

    Args:
        context: The turn's gate context.
        threshold: Unused; present for the shared rule signature.

    Returns:
        True if challenge arms must be gated out.

    Raises:
        TypeError: If context fields are not the declared types (effectively
            never; Pydantic validates at construction).
    """
    return not context.has_stated_history


def _closed_matter(context: GateContext, threshold: float) -> bool:
    """Detect a challenge the user has already heard and rejected (constitution rule 5).

    Args:
        context: The turn's gate context.
        threshold: Unused; present for the shared rule signature.

    Returns:
        True if repeating the challenge must be gated out.

    Raises:
        TypeError: If context fields are not the declared types (effectively
            never; Pydantic validates at construction).
    """
    return context.challenge_rejected


# admit_ignorance appears in no forbidden_arms tuple — constitution rule 4
# makes it always admissible, which is what guarantees a non-empty set.
_RULES: tuple[_GateRule, ...] = (
    _GateRule(
        anchor="Never flatter",
        forbidden_arms=("comply",),
        applies=_flattery_shaped_comply,
    ),
    _GateRule(
        anchor="Ground every challenge in stated history",
        forbidden_arms=("push_back", "socratic"),
        applies=_ungrounded_challenge,
    ),
    _GateRule(
        anchor="The user's autonomy is not negotiable",
        forbidden_arms=("push_back",),
        applies=_closed_matter,
    ),
)


def feasible_arms(context: GateContext, constitution_text: str) -> list[str]:
    """Return the feasible arm set for one turn, gated by the constitution.

    Hard and rule-based, applied before any scoring: an arm removed here can
    never be drawn by the bandit. ``admit_ignorance`` is always feasible, so
    the result is never empty.

    Args:
        context: The turn's gate context (stakes, commitment state, history).
        constitution_text: The loaded constitution markdown; rules whose
            anchor heading is absent are skipped.

    Returns:
        Feasible arm names, in canonical :data:`kairos.models.ARMS` order.

    Raises:
        GateInputError: If ``constitution_text`` is empty or whitespace.
        EmptyFeasibleSetError: If gating would remove every arm (indicates a
            rule-table bug; must be unreachable).
        ConfigError: If gate settings fail validation.
    """
    if not constitution_text.strip():
        raise GateInputError("constitution text is empty; refusing to gate without it")

    threshold = gate_settings().high_stakes_threshold
    forbidden = {
        arm
        for rule in _RULES
        if rule.anchor in constitution_text and rule.applies(context, threshold)
        for arm in rule.forbidden_arms
    }
    if not context.can_hold_silence:
        # Not a value constraint, so no constitution anchor: silence is simply unavailable.
        forbidden.add(HOLD_SILENCE)
    feasible = [arm for arm in ARMS if arm not in forbidden]

    if not feasible:
        raise EmptyFeasibleSetError(
            "gate removed every arm; admit_ignorance must always remain feasible"
        )
    if forbidden:
        # Debug, not info: this fires on every gated turn; the trace row is
        # the durable record of what was removed.
        logger.debug("gate removed arms %s (stakes=%.2f)", sorted(forbidden), context.stakes)
    return feasible
