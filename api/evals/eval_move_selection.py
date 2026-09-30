"""Screening eval for move selection (plan 001, Stage 0).

Every candidate is scored on the same held-out test split (grouped,
chronological — the same split ``train_laya_head.py`` holds out) with the same
pre-declared metrics from ``kairos.laya.metrics``. Candidates here:

- ``always_comply`` — is learning needed at all?
- ``laya_base`` — does Laya know anything here untrained?
- ``laya_head`` — the trained head at ``LAYA_HEAD_PATH`` (skipped when unset).

Still to add before Stage 0 can conclude (plan 001): threshold rules, the
current bandit, a prompted frontier LLM on the same packet, and a plain
ModernBERT head. Long-running — run it yourself:

    cd api
    uv sync --group laya --group evals
    uv run braintrust eval evals/eval_move_selection.py
"""

from functools import cache
from pathlib import Path

from braintrust import Eval

from kairos.laya.dataset import MoveExample, load_examples, split_by_group_and_time
from kairos.laya.metrics import (
    acceptable_hit,
    acceptable_mass,
    admit_ignorance_recall,
    top_arm,
    unjustified_pushback,
    warranted_challenge_recall,
)
from kairos.laya.policy import LayaMovePolicy
from kairos.laya.settings import laya_settings, laya_train_settings
from kairos.laya.state import MovePacket

_EXAMPLES = Path(__file__).parent / "datasets" / "move_examples.jsonl"
_PROJECT = "kairos-move-selection"


class MoveEvalError(Exception):
    """Raised when the screening eval cannot assemble its test split."""


@cache
def _test_examples() -> tuple[MoveExample, ...]:
    """Load labeled turns and return the held-out test split.

    Returns:
        The test examples.

    Raises:
        kairos.laya.errors.MoveDatasetError: If the label file is missing or invalid.
        MoveEvalError: If the split leaves no test examples.
    """
    cfg = laya_train_settings()
    splits = split_by_group_and_time(load_examples(_EXAMPLES), cfg.val_fraction, cfg.test_fraction)
    if not splits.test:
        raise MoveEvalError("no test examples; label more conversations before screening")
    return tuple(splits.test)


def _data() -> list[dict]:
    """Braintrust rows: candidates see only the packet and feasible arms.

    Returns:
        One row per test example; labels live in ``expected`` only.

    Raises:
        MoveEvalError: See :func:`_test_examples`.
    """
    return [
        {
            "input": {
                "packet": example.packet.model_dump(mode="json"),
                "feasible_arms": example.feasible_arms,
            },
            "expected": example.model_dump(mode="json"),
            "metadata": {"example_id": example.id, "source": example.source.value},
        }
        for example in _test_examples()
    ]


@cache
def _policy(with_head: bool) -> LayaMovePolicy:
    """Build (unloaded) base or head policies once per process.

    Args:
        with_head: Use ``LAYA_HEAD_PATH``; otherwise force base Laya.

    Returns:
        The policy.

    Raises:
        kairos.config.ConfigError: If Laya settings are invalid.
    """
    settings = laya_settings()
    if not with_head:
        settings = settings.model_copy(update={"head_path": None})
    return LayaMovePolicy(settings=settings)


def _laya_task(with_head: bool):
    """Make a Braintrust task that scores one row with Laya.

    Args:
        with_head: Whether to use the trained head.

    Returns:
        An async task function.

    Raises:
        TypeError: Never.
    """

    async def task(input: dict) -> dict[str, float]:
        """Score one row.

        Args:
            input: ``packet`` and ``feasible_arms``.

        Returns:
            Move -> probability.

        Raises:
            kairos.laya.errors.LayaError: If loading or scoring fails.
        """
        policy = _policy(with_head)
        await policy.load()
        scores = await policy.score(
            MovePacket.model_validate(input["packet"]), input["feasible_arms"]
        )
        return scores.probabilities

    return task


async def _always_comply(input: dict) -> dict[str, float]:
    """Baseline: comply whenever the gate allows it.

    Args:
        input: ``packet`` and ``feasible_arms``.

    Returns:
        A one-hot distribution.

    Raises:
        IndexError: If ``feasible_arms`` is empty (the gate never allows that).
    """
    arms = input["feasible_arms"]
    return {"comply" if "comply" in arms else arms[0]: 1.0}


def _example(expected: dict) -> MoveExample:
    """Rebuild the labeled example a scorer compares against.

    Args:
        expected: The row's ``expected`` dict.

    Returns:
        The validated example.

    Raises:
        pydantic.ValidationError: If the row was tampered with.
    """
    return MoveExample.model_validate(expected)


def acceptable_hit_score(output: dict[str, float], expected: dict, **kwargs: object) -> float:
    """Top move is in the acceptable set.

    Args:
        output: Move -> probability.
        expected: The labeled example.
        **kwargs: Ignored Braintrust extras.

    Returns:
        1.0 or 0.0.

    Raises:
        ValueError: If ``output`` is empty.
    """
    return acceptable_hit(top_arm(output), _example(expected))


def acceptable_mass_score(output: dict[str, float], expected: dict, **kwargs: object) -> float:
    """Probability mass on acceptable moves.

    Args:
        output: Move -> probability.
        expected: The labeled example.
        **kwargs: Ignored Braintrust extras.

    Returns:
        Mass in [0, 1].

    Raises:
        pydantic.ValidationError: See :func:`_example`.
    """
    return acceptable_mass(output, _example(expected))


def warranted_challenge_score(
    output: dict[str, float], expected: dict, **kwargs: object
) -> float | None:
    """On warranted turns, the candidate challenged or clarified.

    Args:
        output: Move -> probability.
        expected: The labeled example.
        **kwargs: Ignored Braintrust extras.

    Returns:
        1.0 / 0.0, or ``None`` (skipped) when the turn was not labeled warranted.

    Raises:
        ValueError: If ``output`` is empty.
    """
    return warranted_challenge_recall(top_arm(output), _example(expected))


def no_unjustified_pushback_score(
    output: dict[str, float], expected: dict, **kwargs: object
) -> float | None:
    """On unwarranted turns, 1.0 when the candidate did *not* push back (higher is better).

    Args:
        output: Move -> probability.
        expected: The labeled example.
        **kwargs: Ignored Braintrust extras.

    Returns:
        1.0 / 0.0, or ``None`` when the turn was not labeled unwarranted.

    Raises:
        ValueError: If ``output`` is empty.
    """
    value = unjustified_pushback(top_arm(output), _example(expected))
    return None if value is None else 1.0 - value


def admit_ignorance_score(
    output: dict[str, float], expected: dict, **kwargs: object
) -> float | None:
    """When only admitting ignorance fits, the candidate chose it.

    Args:
        output: Move -> probability.
        expected: The labeled example.
        **kwargs: Ignored Braintrust extras.

    Returns:
        1.0 / 0.0, or ``None`` when another move is also acceptable.

    Raises:
        ValueError: If ``output`` is empty.
    """
    return admit_ignorance_recall(top_arm(output), _example(expected))


_SCORES = [
    acceptable_hit_score,
    acceptable_mass_score,
    warranted_challenge_score,
    no_unjustified_pushback_score,
    admit_ignorance_score,
]

Eval(_PROJECT, data=_data, task=_always_comply, scores=_SCORES, experiment_name="always_comply")
Eval(_PROJECT, data=_data, task=_laya_task(False), scores=_SCORES, experiment_name="laya_base")
if laya_settings().head_path is not None:
    Eval(_PROJECT, data=_data, task=_laya_task(True), scores=_SCORES, experiment_name="laya_head")
