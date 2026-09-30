"""Head-only training pieces: encoding, the two losses, and probability readout.

Two losses for the two label shapes (plan 001):

- **Acceptable-set log loss**: ``-log P(move in acceptable set)``. A proper
  scoring rule for set-valued labels — it rewards mass on any acceptable move
  without inventing a single right answer.
- **Bradley-Terry pairwise loss**: ``-log sigmoid(logit_winner - logit_loser)``,
  weighted by rater trust. Ties ("both fine"/"both bad") never enter it.

Encoding reuses the same ``laya.Agent`` internals as Laya's own
``laya.calibrate.records_from_labeled`` (``_check_question``, ``_to_internal``,
``_encode_state``); ``laya`` is pinned so an upgrade is a deliberate change.
Requires the ``laya`` dependency group (``torch``).
"""

import logging
import math
import random
from dataclasses import dataclass

import torch
from laya.common import collate_items

from kairos.laya.dataset import MoveExample, PairwiseJudgment
from kairos.laya.errors import TrainingError
from kairos.laya.policy import LayaMovePolicy
from kairos.laya.question import QUESTION_ID, for_arms, validate_arms

logger = logging.getLogger(__name__)

# Laya's DecisionModel fills padded option slots with this logit.
_PAD_LOGIT = -1e4


@dataclass(frozen=True)
class PreparedRow:
    """One example encoded for a forward pass.

    Attributes:
        example: The labeled turn.
        items: Laya-encoded question rows (exactly one: the move question).
        slot_arms: Move shown in each option slot, in slot order.
    """

    example: MoveExample
    items: list[dict]
    slot_arms: list[str]


def prepare_row(
    policy: LayaMovePolicy, example: MoveExample, rng: random.Random | None
) -> PreparedRow:
    """Pack and encode one example, optionally shuffling option slots.

    Shuffling slot order each epoch keeps the head from learning "the second
    option is usually right" (the public stop-completion fine-tune did the same).

    Args:
        policy: A loaded policy (its agent, question, and budgets are used).
        example: The labeled turn.
        rng: Generator for slot shuffling; ``None`` keeps canonical order.

    Returns:
        The :class:`PreparedRow`.

    Raises:
        TrainingError: If Laya rejects the question or cannot place every option
            marker within the token budget (wraps ``ValueError``).
        kairos.laya.errors.StatePackError: If the packet cannot be packed.
    """
    agent = policy.agent
    arms = validate_arms(example.feasible_arms)
    order = list(range(len(arms)))
    if rng is not None:
        rng.shuffle(order)
    definition = for_arms(policy.question, arms, option_order=order)
    packed = policy.pack(example.packet)
    try:
        agent._check_question(QUESTION_ID, definition)
        internal = {QUESTION_ID: agent._to_internal(definition)}
        items = agent._encode_state(
            packed.state,
            [QUESTION_ID],
            internal,
            max_len=policy.settings.max_len,
            head_max_len=policy.settings.head_max_len,
        )
    except ValueError as exc:
        logger.exception("laya could not encode example %s", example.id)
        raise TrainingError(f"example {example.id} cannot be encoded: {exc}") from exc
    return PreparedRow(example=example, items=items, slot_arms=[arms[i] for i in order])


def forward_logits(policy: LayaMovePolicy, rows: list[PreparedRow]) -> torch.Tensor:
    """Run the decision model on prepared rows with the encoder detached.

    Args:
        policy: A loaded policy.
        rows: Prepared rows (one question each).

    Returns:
        Raw option logits, shape ``(len(rows), max_options)``, in slot order;
        padded slots hold a large negative logit.

    Raises:
        TrainingError: If collation produced no batch.
    """
    agent = policy.agent
    batch = collate_items([row.items for row in rows], agent.tok.pad_token_id)
    if batch is None:
        raise TrainingError("empty batch")
    device = agent.device
    logits, _act = agent.model(
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["marker_pos"].to(device),
        batch["marker_mask"].to(device),
        batch["qtype"].to(device),
        detach_encoder=True,
    )
    return logits.float()


def acceptable_set_loss(logits: torch.Tensor, rows: list[PreparedRow]) -> torch.Tensor:
    """Mean ``-log P(acceptable set)`` over the batch.

    Args:
        logits: Slot-order logits from :func:`forward_logits`.
        rows: The rows those logits belong to.

    Returns:
        Scalar loss tensor.

    Raises:
        TrainingError: If a row has no acceptable move among its slots.
    """
    acceptable = torch.zeros_like(logits, dtype=torch.bool)
    for i, row in enumerate(rows):
        allowed = set(row.example.acceptable_arms)
        for slot, arm in enumerate(row.slot_arms):
            acceptable[i, slot] = arm in allowed
    if not bool(acceptable.any(dim=1).all()):
        raise TrainingError("a row has no acceptable move among its options")
    log_all = torch.logsumexp(logits, dim=1)
    log_ok = torch.logsumexp(logits.masked_fill(~acceptable, _PAD_LOGIT), dim=1)
    return (log_all - log_ok).mean()


def pairwise_loss(
    logits: torch.Tensor,
    rows: list[PreparedRow],
    judgments: dict[str, list[PairwiseJudgment]],
) -> torch.Tensor | None:
    """Weighted Bradley-Terry loss over decisive judgments on the batch's examples.

    Args:
        logits: Slot-order logits from :func:`forward_logits`.
        rows: The rows those logits belong to.
        judgments: Example id -> its pairwise judgments.

    Returns:
        Scalar loss, or ``None`` when no decisive judgment touches the batch.

    Raises:
        KeyError: Never; missing ids simply contribute nothing.
    """
    terms: list[torch.Tensor] = []
    weights: list[float] = []
    for i, row in enumerate(rows):
        slot_of = {arm: slot for slot, arm in enumerate(row.slot_arms)}
        for judgment in judgments.get(row.example.id, []):
            pair = judgment.winner_loser()
            if pair is None or pair[0] not in slot_of or pair[1] not in slot_of:
                continue
            diff = logits[i, slot_of[pair[0]]] - logits[i, slot_of[pair[1]]]
            terms.append(-torch.nn.functional.logsigmoid(diff))
            weights.append(judgment.rater_weight)
    if not terms or sum(weights) == 0.0:
        return None
    weight_tensor = torch.tensor(weights, device=logits.device)
    return (torch.stack(terms) * weight_tensor).sum() / weight_tensor.sum()


def choice_temperature(policy: LayaMovePolicy, n_options: int) -> float:
    """The temperature Laya applies to a choice question with ``n_options`` options.

    Args:
        policy: A loaded policy.
        n_options: Option count.

    Returns:
        The per-bucket temperature if fitted, else the choice-type scalar.

    Raises:
        LayaUnavailableError: If the policy has not been loaded.
    """
    from laya.common import QTYPES, temp_bucket

    agent = policy.agent
    choice = QTYPES["choice"]
    return float(
        agent.temperature_by_options.get(temp_bucket(choice, n_options), agent.temperature[choice])
    )


@torch.no_grad()
def predict_probabilities(
    policy: LayaMovePolicy, rows: list[PreparedRow], batch_size: int, *, temperature: bool
) -> list[dict[str, float]]:
    """Move probabilities for prepared rows, keyed by arm.

    Args:
        policy: A loaded policy.
        rows: Prepared rows (any slot order).
        batch_size: Rows per forward pass.
        temperature: Apply Laya's fitted choice temperature (as scoring does).

    Returns:
        One move -> probability mapping per row.

    Raises:
        TrainingError: If a batch cannot be collated.
    """
    out: list[dict[str, float]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        logits = forward_logits(policy, chunk).cpu()
        for i, row in enumerate(chunk):
            k = len(row.slot_arms)
            scale = choice_temperature(policy, k) if temperature else 1.0
            probs = torch.softmax(logits[i, :k] / scale, dim=0).tolist()
            out.append(dict(zip(row.slot_arms, probs, strict=True)))
    return out


@torch.no_grad()
def fit_set_temperature(
    policy: LayaMovePolicy, rows: list[PreparedRow], batch_size: int
) -> float | None:
    """Fit the choice temperature that minimizes set log loss, and install it on the agent.

    Laya's own fitter minimizes cross-entropy against a soft target; with set labels
    the only soft target available (uniform over acceptable moves) punishes putting
    confident mass on one acceptable move, which inflates the temperature. This fits
    the objective the head was trained on instead, by grid search over Laya's
    allowed temperature range.

    Args:
        policy: A loaded policy with the trained head in place.
        rows: Validation rows (canonical slot order).
        batch_size: Rows per forward pass.

    Returns:
        The installed temperature, or ``None`` (nothing installed) when there are
        fewer rows than Laya's own type-level floor.

    Raises:
        TrainingError: If a batch cannot be collated.
    """
    from laya.calibrate import MIN_TYPE_N
    from laya.common import QTYPES, TEMP_MAX, TEMP_MIN, temp_bucket

    if len(rows) < MIN_TYPE_N:
        return None
    scaled: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        logits = forward_logits(policy, chunk).cpu()
        for i, row in enumerate(chunk):
            allowed = set(row.example.acceptable_arms)
            mask = torch.tensor([arm in allowed for arm in row.slot_arms])
            scaled.append((logits[i, : len(row.slot_arms)], mask))

    grid = torch.exp(torch.linspace(math.log(TEMP_MIN), math.log(TEMP_MAX), 91))

    def set_nll(temperature: float) -> float:
        """Mean ``-log P(acceptable set)`` at one temperature.

        Args:
            temperature: Candidate temperature.

        Returns:
            The mean set log loss over validation rows.

        Raises:
            ZeroDivisionError: Never; ``scaled`` is non-empty past the floor check.
        """
        return sum(
            float(torch.logsumexp(z / temperature, 0) - torch.logsumexp(z[m] / temperature, 0))
            for z, m in scaled
        ) / len(scaled)

    best = min((float(t) for t in grid), key=set_nll)
    agent = policy.agent
    choice = QTYPES["choice"]
    agent.temperature[choice] = best
    for k in {len(row.slot_arms) for row in rows}:
        agent.temperature_by_options[temp_bucket(choice, k)] = best
    return best


def pair_accuracy(
    probabilities: list[dict[str, float]],
    rows: list[PreparedRow],
    judgments: dict[str, list[PairwiseJudgment]],
) -> float | None:
    """Share of decisive judgments where the model ranks the winner above the loser.

    Args:
        probabilities: Move probabilities per row.
        rows: The rows, same order.
        judgments: Example id -> its pairwise judgments.

    Returns:
        Weighted accuracy, or ``None`` when no decisive judgment applies.

    Raises:
        ValueError: If the two lists differ in length.
    """
    correct = total = 0.0
    for probs, row in zip(probabilities, rows, strict=True):
        for judgment in judgments.get(row.example.id, []):
            pair = judgment.winner_loser()
            if pair is None or pair[0] not in probs or pair[1] not in probs:
                continue
            total += judgment.rater_weight
            if probs[pair[0]] > probs[pair[1]]:
                correct += judgment.rater_weight
    return correct / total if total else None


def mean_set_log_loss(probabilities: list[dict[str, float]], rows: list[PreparedRow]) -> float:
    """Mean ``-log P(acceptable set)`` from probabilities (for early stopping).

    Args:
        probabilities: Move probabilities per row.
        rows: The rows, same order.

    Returns:
        The mean loss (lower is better).

    Raises:
        ZeroDivisionError: If ``rows`` is empty.
    """
    losses = [
        -math.log(max(1e-12, sum(probs.get(arm, 0.0) for arm in row.example.acceptable_arms)))
        for probs, row in zip(probabilities, rows, strict=True)
    ]
    return sum(losses) / len(losses)
