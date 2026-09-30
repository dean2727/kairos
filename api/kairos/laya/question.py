"""The versioned Laya move question, restricted to the gate's feasible arms.

The question text lives in ``prompts/move_question.json`` (prompts are files,
never inline strings). Its content hash is stamped into every head checkpoint,
so a head trained on one wording refuses to score with another.
"""

import hashlib
import json
import logging
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from kairos.laya.errors import MoveQuestionError
from kairos.models import ARMS

logger = logging.getLogger(__name__)

_QUESTION_FILE = Path(__file__).parent / "prompts" / "move_question.json"

# Key the move answer is returned under in Laya's ``answers`` dict.
QUESTION_ID = "move"


class _QuestionFile(BaseModel):
    """On-disk shape of ``move_question.json``."""

    model_config = ConfigDict(extra="forbid")

    about: str = ""
    instructions: str
    criteria: dict[str, str]


class MoveQuestion(BaseModel):
    """The loaded move question plus the hash that versions it.

    Attributes:
        instructions: What Laya is asked to decide.
        criteria: Arm name -> one-line description, one per arm in ``ARMS``.
        content_hash: sha256 of the file bytes (first 16 hex chars).
    """

    model_config = ConfigDict(frozen=True)

    instructions: str
    criteria: dict[str, str]
    content_hash: str


def load_move_question(path: Path | None = None) -> MoveQuestion:
    """Load and validate the move question file.

    Args:
        path: Override for the question file; defaults to the packaged one.

    Returns:
        The validated :class:`MoveQuestion`.

    Raises:
        MoveQuestionError: If the file is missing, is not valid JSON of the
            expected shape, or does not cover exactly the arms in ``ARMS``.
    """
    source = path if path is not None else _QUESTION_FILE
    try:
        raw = source.read_bytes()
        parsed = _QuestionFile.model_validate(json.loads(raw))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.exception("move question unreadable at %s", source)
        raise MoveQuestionError(f"move question unreadable at {source}: {exc}") from exc

    if set(parsed.criteria) != set(ARMS):
        missing = sorted(set(ARMS) - set(parsed.criteria))
        extra = sorted(set(parsed.criteria) - set(ARMS))
        raise MoveQuestionError(
            f"move question must cover exactly ARMS; missing={missing} extra={extra}"
        )
    if any(not text.strip() for text in parsed.criteria.values()):
        raise MoveQuestionError("every arm needs a non-empty criterion")

    return MoveQuestion(
        instructions=parsed.instructions,
        criteria=parsed.criteria,
        content_hash=hashlib.sha256(raw).hexdigest()[:16],
    )


@lru_cache
def move_question() -> MoveQuestion:
    """Load the packaged move question once per process.

    Returns:
        The cached :class:`MoveQuestion`.

    Raises:
        MoveQuestionError: See :func:`load_move_question`.
    """
    return load_move_question()


def validate_arms(arms: Sequence[str]) -> list[str]:
    """Check an arm set and return it in canonical ``ARMS`` order.

    Args:
        arms: Arm names, typically the gate's feasible set.

    Returns:
        The same arms, deduplicated, in canonical order.

    Raises:
        MoveQuestionError: If the set is empty or names an unknown arm.
    """
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        raise MoveQuestionError(f"unknown arms: {unknown}")
    ordered = [arm for arm in ARMS if arm in set(arms)]
    if not ordered:
        raise MoveQuestionError("arm set is empty; the gate always leaves at least one arm")
    return ordered


def for_arms(
    question: MoveQuestion, arms: Sequence[str], option_order: Sequence[int] | None = None
) -> dict:
    """Render the Laya question definition for one turn's feasible arms.

    Only feasible arms become options, so Laya can never score a move the
    constitution gate removed.

    Args:
        question: The loaded move question.
        arms: Feasible arms for this turn.
        option_order: Optional slot permutation (training shuffles it to fight
            position bias); Laya un-permutes probabilities before returning them.

    Returns:
        A Laya ``choice`` question definition whose criteria keys are the
        feasible arms in canonical order.

    Raises:
        MoveQuestionError: If ``arms`` is invalid or ``option_order`` is not a
            permutation of the option indices.
    """
    ordered = validate_arms(arms)
    definition: dict = {
        "type": "choice",
        "instructions": question.instructions,
        "criteria": {arm: question.criteria[arm] for arm in ordered},
    }
    if option_order is not None:
        if sorted(option_order) != list(range(len(ordered))):
            raise MoveQuestionError(
                f"option_order {list(option_order)} is not a permutation of {len(ordered)} options"
            )
        definition["option_order"] = [int(index) for index in option_order]
    return definition
