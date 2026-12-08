"""Eval for the hold-or-answer choice at the end of a robot turn.

Each row is a moment where the person stopped talking, labeled by hand: should
Kairos have held silence (they were mid-thought) or answered? The task runs the
real readers and calibration on the words, then draws the move many times from
the bandit (fixed seeds) and reports how often it held. The score is agreement
with the label.

With no user id set, the bandit draws from the population prior, so this is a
baseline. Set ``HOLD_EVAL_USER_ID`` to draw from that user's learned posteriors
in the database and see whether learning pulls toward the labels.

    cd api && uv run braintrust eval evals/eval_hold_silence.py
"""

import asyncio
import uuid
from functools import lru_cache

from braintrust import Eval
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from evals.common import load_dataset
from kairos.config import openrouter_settings
from kairos.db.engine import build_engine, build_session_factory
from kairos.decision.bandit import choose_arm
from kairos.decision.calibration import default_registry
from kairos.decision.orchestrator import RelationshipState, _gate_context
from kairos.decision.readers import extract_features
from kairos.decision.readers_types import ReaderInput
from kairos.models import HOLD_SILENCE, ArmPosterior
from kairos.repository import PostgresRepository
from kairos.sensei import load_corpus


class HoldEvalSettings(BaseSettings):
    """Knobs for this eval.

    Attributes:
        draws: Bandit draws per row; the hold rate is measured over these.
        user_id: Whose learned posteriors to draw from. Omitted, the
            population prior.
    """

    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    draws: int = Field(50, gt=0, validation_alias="HOLD_EVAL_DRAWS")
    user_id: uuid.UUID | None = Field(None, validation_alias="HOLD_EVAL_USER_ID")


@lru_cache
def _settings() -> HoldEvalSettings:
    """Load the eval's settings once.

    Returns:
        The settings.

    Raises:
        pydantic.ValidationError: If an override is malformed.
    """
    return HoldEvalSettings()


class _Posteriors:
    """The one repository read the bandit needs: the posteriors to draw from."""

    def __init__(self, stored: dict[str, ArmPosterior]) -> None:
        """Hold the posteriors.

        Args:
            stored: Arm name to posterior; missing arms use the prior.

        Raises:
            Exception: Never.
        """
        self._stored = stored

    async def get_posteriors(self, user_id: uuid.UUID) -> dict[str, ArmPosterior]:
        """Return the posteriors held.

        Args:
            user_id: Ignored; one user per run.

        Returns:
            The posteriors.

        Raises:
            Exception: Never.
        """
        return self._stored


async def _load_posteriors(user_id: uuid.UUID | None) -> _Posteriors:
    """Read a user's learned posteriors, or none for the population prior.

    Args:
        user_id: Whose posteriors to read.

    Returns:
        The posteriors to draw from.

    Raises:
        kairos.repository.RepositoryError: If the database cannot be read.
    """
    if user_id is None:
        return _Posteriors({})
    engine = build_engine()
    try:
        return _Posteriors(
            await PostgresRepository(build_session_factory(engine)).get_posteriors(user_id)
        )
    finally:
        await engine.dispose()


async def task(input: dict) -> dict:
    """Read one pause moment and measure how often the bandit holds on it.

    Args:
        input: ``transcript``, the words said before the pause.

    Returns:
        ``hold_rate`` in [0, 1], and the arms drawn, for display.

    Raises:
        kairos.decision.readers_errors.ReaderError: If the readers cannot run.
        kairos.repository.RepositoryError: If posteriors cannot be read.
    """
    settings = _settings()
    raw = await extract_features(ReaderInput(transcript=input["transcript"]))
    calibrated = default_registry().calibrate_all(raw, openrouter_settings().model_reader)
    context = _gate_context(calibrated, RelationshipState(can_hold_silence=True))
    constitution = (await asyncio.to_thread(load_corpus)).constitution
    posteriors = await _load_posteriors(settings.user_id)
    user_id = settings.user_id or uuid.uuid4()
    chosen = [
        (
            await choose_arm(
                user_id, calibrated, context, posteriors, constitution_text=constitution, seed=seed
            )
        ).chosen_arm
        for seed in range(settings.draws)
    ]
    return {"hold_rate": chosen.count(HOLD_SILENCE) / len(chosen), "arms": sorted(set(chosen))}


def hold_agreement(output: dict, expected: dict, **kwargs: object) -> float:
    """Score: how often the draw matched the label.

    Args:
        output: The task's hold rate.
        expected: ``hold`` true when Kairos should have stayed quiet.
        **kwargs: Ignored Braintrust extras.

    Returns:
        The hold rate for a hold label, one minus it for an answer label.

    Raises:
        KeyError: If a row is missing its label.
    """
    rate = output["hold_rate"]
    return rate if expected["hold"] else 1.0 - rate


Eval(
    "kairos-decision",
    data=lambda: load_dataset("hold_silence"),
    task=task,
    scores=[hold_agreement],
    experiment_name="hold_silence",
)
