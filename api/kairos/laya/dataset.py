"""Label schemas shared by blind self-labeling, the preference study, and training.

Two label shapes, matching how people actually judge (plan 002):

- :class:`MoveExample` — a turn with the *set* of acceptable moves (and the set
  that is not), plus whether anything in it was worth challenging. Sets, because
  several moves are often fine; forcing one "best" manufactures certainty.
- :class:`PairwiseJudgment` — one rater comparing two moves' replies on a turn.

Both are line-delimited JSON. Splits never cut a conversation/owner group and
are chronological, so a model is always tested on turns later than it trained on.
"""

import hashlib
import json
import logging
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from kairos.laya.errors import MoveDatasetError
from kairos.laya.state import MovePacket
from kairos.models import ARMS

logger = logging.getLogger(__name__)


class ExampleSource(StrEnum):
    """Where a labeled turn came from."""

    SELF_LABEL = "self_label"  # Dean's own logged turns, labeled with the chosen arm hidden
    STUDY = "study"  # preference-study excerpt, labels aggregated from raters
    PLANTED = "planted"  # planted-flaw item; warrantedness known by construction (anchor)


class ReasonCode(StrEnum):
    """The fixed reason list raters pick from (plan 002)."""

    CAUGHT_REAL_PROBLEM = "caught_real_problem"
    RAISED_NON_ISSUE = "raised_non_issue"
    TOO_LONG_OR_PREACHY = "too_long_or_preachy"
    DODGED_THE_QUESTION = "dodged_the_question"
    INVENTED_SOMETHING = "invented_something"
    ADMITTED_UNCERTAINTY_WELL = "admitted_uncertainty_well"
    UNNECESSARY_QUESTION = "unnecessary_question"
    OTHER = "other"


class Verdict(StrEnum):
    """A rater's pairwise verdict."""

    A = "a"
    B = "b"
    BOTH_FINE = "both_fine"
    BOTH_BAD = "both_bad"


class RaterRole(StrEnum):
    """Who is judging: outside raters judge warrantedness, owners judge burden."""

    OUTSIDE = "outside"
    OWNER = "owner"


def _check_arms(arms: list[str], field: str) -> None:
    """Reject arm names outside the canonical list.

    Args:
        arms: Arm names to check.
        field: Field name for the error message.

    Raises:
        ValueError: If any arm is unknown (surfaces as a ValidationError).
    """
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        raise ValueError(f"{field} names unknown arms {unknown}")


class MoveExample(BaseModel):
    """One labeled turn.

    Attributes:
        id: Stable example id (study excerpt id or trace id).
        source: Where the label came from.
        group_id: Conversation (or owner) id; splits never cut a group.
        created_at: When the turn happened — drives chronological splits.
        packet: The evidence every candidate sees.
        feasible_arms: Arms the gate allowed (all six for study excerpts).
        acceptable_arms: Moves judged fine here (non-empty).
        unacceptable_arms: Moves judged wrong here.
        warranted: Was anything in the turn worth challenging? ``None`` if unasked.
        highlight: The span raters pointed at when ``warranted`` is true.
        notes: Free-text labeling notes; never used as a training input.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    source: ExampleSource
    group_id: str
    created_at: datetime
    packet: MovePacket
    feasible_arms: list[str] = Field(default_factory=lambda: list(ARMS))
    acceptable_arms: list[str]
    unacceptable_arms: list[str] = Field(default_factory=list)
    warranted: bool | None = None
    highlight: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent_sets(self) -> "MoveExample":
        """Check arm names and set relationships.

        Returns:
            The validated example.

        Raises:
            ValueError: If an arm is unknown, the acceptable set is empty or
                outside the feasible set, or the two label sets overlap.
        """
        for field in ("feasible_arms", "acceptable_arms", "unacceptable_arms"):
            _check_arms(getattr(self, field), field)
        if not self.acceptable_arms:
            raise ValueError("acceptable_arms must name at least one move")
        if not set(self.acceptable_arms) <= set(self.feasible_arms):
            raise ValueError("acceptable_arms must be a subset of feasible_arms")
        if set(self.acceptable_arms) & set(self.unacceptable_arms):
            raise ValueError("a move cannot be both acceptable and unacceptable")
        return self


class PairwiseJudgment(BaseModel):
    """One rater's comparison of two moves' replies on one turn.

    Attributes:
        example_id: The :class:`MoveExample` this judgment is about.
        arm_a: Move behind reply A.
        arm_b: Move behind reply B.
        verdict: A, B, both fine, or both bad.
        rater_id: Pseudonymous rater id.
        rater_role: Outside rater or the turn's owner.
        reason: One code from the fixed list.
        rater_weight: Down-weights raters who miss planted flaws (1.0 = full trust).
        profile_shown: Whether reply generation saw the owner's profile.
    """

    model_config = ConfigDict(frozen=True)

    example_id: str
    arm_a: str
    arm_b: str
    verdict: Verdict
    rater_id: str
    rater_role: RaterRole
    reason: ReasonCode | None = None
    rater_weight: float = Field(1.0, ge=0.0, le=1.0)
    profile_shown: bool = False

    @model_validator(mode="after")
    def _distinct_known_arms(self) -> "PairwiseJudgment":
        """Check both arms are known and different.

        Returns:
            The validated judgment.

        Raises:
            ValueError: If an arm is unknown or both sides are the same move.
        """
        _check_arms([self.arm_a, self.arm_b], "arm_a/arm_b")
        if self.arm_a == self.arm_b:
            raise ValueError("a pairwise judgment needs two different moves")
        return self

    def winner_loser(self) -> tuple[str, str] | None:
        """Return (winner, loser) for a decisive verdict.

        Returns:
            The ordered pair, or ``None`` for "both fine" / "both bad" — ties are
            never read as a vote for either move.

        Raises:
            TypeError: Never.
        """
        if self.verdict is Verdict.A:
            return self.arm_a, self.arm_b
        if self.verdict is Verdict.B:
            return self.arm_b, self.arm_a
        return None


class MoveSplits(BaseModel):
    """Grouped, chronological train/val/test splits plus planted anchors.

    Anchors (planted-flaw items) always train and are also reported on their own,
    as a regression check — they are not held out.
    """

    model_config = ConfigDict(frozen=True)

    train: list[MoveExample]
    val: list[MoveExample]
    test: list[MoveExample]
    anchors: list[MoveExample]


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into dicts.

    Args:
        path: File to read.

    Returns:
        One dict per non-blank line.

    Raises:
        MoveDatasetError: If the file is missing or a line is not valid JSON.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("label file unreadable: %s", path)
        raise MoveDatasetError(f"label file unreadable: {path}: {exc}") from exc


def load_examples(path: Path) -> list[MoveExample]:
    """Load labeled turns from JSONL.

    Args:
        path: A ``MoveExample``-per-line file.

    Returns:
        The validated examples.

    Raises:
        MoveDatasetError: If the file is unreadable, a row fails validation, or
            two rows share an id.
    """
    try:
        examples = [MoveExample.model_validate(row) for row in _read_jsonl(path)]
    except ValidationError as exc:
        logger.exception("invalid example row in %s", path)
        raise MoveDatasetError(f"invalid example row in {path}: {exc}") from exc
    ids = [example.id for example in examples]
    if len(ids) != len(set(ids)):
        raise MoveDatasetError(f"duplicate example ids in {path}")
    return examples


def load_judgments(path: Path, example_ids: set[str]) -> list[PairwiseJudgment]:
    """Load pairwise judgments from JSONL and check they point at known examples.

    Args:
        path: A ``PairwiseJudgment``-per-line file.
        example_ids: Ids of the loaded examples.

    Returns:
        The validated judgments.

    Raises:
        MoveDatasetError: If the file is unreadable, a row fails validation, or a
            judgment references an unknown example.
    """
    try:
        judgments = [PairwiseJudgment.model_validate(row) for row in _read_jsonl(path)]
    except ValidationError as exc:
        logger.exception("invalid judgment row in %s", path)
        raise MoveDatasetError(f"invalid judgment row in {path}: {exc}") from exc
    orphans = sorted({j.example_id for j in judgments} - example_ids)
    if orphans:
        raise MoveDatasetError(f"judgments reference unknown examples: {orphans[:5]}")
    return judgments


def split_by_group_and_time(
    examples: list[MoveExample], val_fraction: float, test_fraction: float
) -> MoveSplits:
    """Split examples by group, chronologically, holding the latest groups out.

    Groups are ordered by their earliest turn; the latest ``test_fraction`` of
    groups become test, the next ``val_fraction`` become val, the rest train.
    Deterministic, so training and the screening eval see the same test set.

    Args:
        examples: All labeled turns.
        val_fraction: Share of (non-anchor) groups for validation.
        test_fraction: Share of (non-anchor) groups for the final test.

    Returns:
        The :class:`MoveSplits`.

    Raises:
        MoveDatasetError: If fractions leave no training groups.
    """
    anchors = [e for e in examples if e.source is ExampleSource.PLANTED]
    pool = [e for e in examples if e.source is not ExampleSource.PLANTED]

    first_seen: dict[str, datetime] = {}
    for example in pool:
        seen = first_seen.get(example.group_id)
        first_seen[example.group_id] = (
            example.created_at if seen is None else min(seen, example.created_at)
        )
    groups = sorted(first_seen, key=lambda gid: (first_seen[gid], gid))

    n_test = round(len(groups) * test_fraction)
    n_val = round(len(groups) * val_fraction)
    if groups and len(groups) - n_test - n_val < 1:
        raise MoveDatasetError(
            f"{len(groups)} groups cannot fill val={val_fraction} and test={test_fraction}"
        )
    train_groups = set(groups[: len(groups) - n_test - n_val])
    val_groups = set(groups[len(groups) - n_test - n_val : len(groups) - n_test])

    return MoveSplits(
        train=[e for e in pool if e.group_id in train_groups] + anchors,
        val=[e for e in pool if e.group_id in val_groups],
        test=[e for e in pool if e.group_id not in train_groups and e.group_id not in val_groups],
        anchors=anchors,
    )


def data_hash(examples: list[MoveExample], judgments: list[PairwiseJudgment]) -> str:
    """Content hash of a training set, stamped into the head's metadata.

    Args:
        examples: The labeled turns used.
        judgments: The pairwise judgments used.

    Returns:
        First 16 hex chars of a sha256 over the canonical JSON of both lists.

    Raises:
        TypeError: Never; both lists hold validated models.
    """
    digest = hashlib.sha256()
    for line in sorted(e.model_dump_json() for e in examples):
        digest.update(line.encode())
    for line in sorted(j.model_dump_json() for j in judgments):
        digest.update(line.encode())
    return digest.hexdigest()[:16]
