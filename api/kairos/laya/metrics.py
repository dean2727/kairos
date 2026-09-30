"""Pre-declared screening metrics (plan 001, Stage 0), shared by training and evals.

Pure Python so any candidate — Laya, a prompted LLM, rules, the bandit — is
scored by the same code. Each per-example metric returns ``None`` when it does
not apply to that example, so averages only count examples that bear on them.
"""

from collections.abc import Iterable, Mapping

from kairos.laya.dataset import MoveExample

# Moves that act on "something here is worth challenging or clarifying".
CHALLENGE_ARMS = ("push_back", "socratic", "clarify")


def top_arm(probabilities: Mapping[str, float]) -> str:
    """Return the highest-probability move (ties go to canonical order via dict order).

    Args:
        probabilities: Move -> probability.

    Returns:
        The top move.

    Raises:
        ValueError: If ``probabilities`` is empty.
    """
    if not probabilities:
        raise ValueError("no probabilities to choose from")
    return max(probabilities, key=lambda arm: probabilities[arm])


def acceptable_hit(top: str, example: MoveExample) -> float:
    """1.0 when the top move is in the labeled acceptable set.

    Args:
        top: The candidate's chosen move.
        example: The labeled turn.

    Returns:
        1.0 or 0.0.

    Raises:
        TypeError: Never.
    """
    return 1.0 if top in example.acceptable_arms else 0.0


def acceptable_mass(probabilities: Mapping[str, float], example: MoveExample) -> float:
    """Probability mass the candidate put on acceptable moves (a proper score for sets).

    Args:
        probabilities: Move -> probability (a hard choice is one-hot).
        example: The labeled turn.

    Returns:
        Mass in [0, 1].

    Raises:
        TypeError: Never.
    """
    return float(sum(probabilities.get(arm, 0.0) for arm in example.acceptable_arms))


def warranted_challenge_recall(top: str, example: MoveExample) -> float | None:
    """On turns worth challenging, 1.0 when the candidate challenged or clarified.

    Args:
        top: The candidate's chosen move.
        example: The labeled turn.

    Returns:
        1.0 / 0.0, or ``None`` when the turn was not labeled warranted.

    Raises:
        TypeError: Never.
    """
    if example.warranted is not True:
        return None
    return 1.0 if top in CHALLENGE_ARMS else 0.0


def unjustified_pushback(top: str, example: MoveExample) -> float | None:
    """On turns with nothing worth challenging, 1.0 when the candidate pushed back.

    Lower is better; plan 001 caps it regardless of recall.

    Args:
        top: The candidate's chosen move.
        example: The labeled turn.

    Returns:
        1.0 / 0.0, or ``None`` when the turn was not labeled unwarranted.

    Raises:
        TypeError: Never.
    """
    if example.warranted is not False:
        return None
    return 1.0 if top == "push_back" else 0.0


def admit_ignorance_recall(top: str, example: MoveExample) -> float | None:
    """On turns where only admitting ignorance is acceptable, 1.0 when chosen.

    Args:
        top: The candidate's chosen move.
        example: The labeled turn.

    Returns:
        1.0 / 0.0, or ``None`` when admitting ignorance is not the only fit.

    Raises:
        TypeError: Never.
    """
    if set(example.acceptable_arms) != {"admit_ignorance"}:
        return None
    return 1.0 if top == "admit_ignorance" else 0.0


def mean_defined(values: Iterable[float | None]) -> float | None:
    """Average the values that apply, ignoring ``None``.

    Args:
        values: Per-example metric values.

    Returns:
        The mean, or ``None`` when no example applied.

    Raises:
        TypeError: Never.
    """
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def summarize(
    predictions: list[Mapping[str, float]], examples: list[MoveExample]
) -> dict[str, float | None]:
    """Compute every screening metric over aligned predictions and examples.

    Args:
        predictions: One move -> probability mapping per example.
        examples: The labeled turns, same order.

    Returns:
        Metric name -> mean over applicable examples (``None`` if none applied).

    Raises:
        ValueError: If the two lists differ in length.
    """
    if len(predictions) != len(examples):
        raise ValueError("predictions and examples must align")
    tops = [top_arm(p) for p in predictions]
    return {
        "n": float(len(examples)),
        "acceptable_hit": mean_defined(
            acceptable_hit(t, e) for t, e in zip(tops, examples, strict=True)
        ),
        "acceptable_mass": mean_defined(
            acceptable_mass(p, e) for p, e in zip(predictions, examples, strict=True)
        ),
        "warranted_challenge_recall": mean_defined(
            warranted_challenge_recall(t, e) for t, e in zip(tops, examples, strict=True)
        ),
        "unjustified_pushback": mean_defined(
            unjustified_pushback(t, e) for t, e in zip(tops, examples, strict=True)
        ),
        "admit_ignorance_recall": mean_defined(
            admit_ignorance_recall(t, e) for t, e in zip(tops, examples, strict=True)
        ),
    }
