"""Train a Laya move-selection head on human labels (plan 001, Stage 1).

Encoder frozen; only the decision head trains. Long-running — run it yourself:

    cd api
    uv sync --group laya
    uv run python scripts/train_laya_head.py \
        --examples evals/datasets/move_examples.jsonl \
        --judgments evals/datasets/move_judgments.jsonl

Writes ``<LAYA_HEAD_OUTPUT_DIR>/<head version>/`` with ``head.safetensors``,
``head_meta.json`` (data hash, split sizes, val/test metrics), and Laya's
``calibration.json``. Point ``LAYA_HEAD_PATH`` at that directory to score with it.
"""

import argparse
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

import torch

from kairos.laya.dataset import (
    MoveExample,
    PairwiseJudgment,
    data_hash,
    load_examples,
    load_judgments,
    split_by_group_and_time,
)
from kairos.laya.errors import TrainingError
from kairos.laya.head import (
    CALIBRATION_FILE,
    TRAINABLE_PREFIXES,
    HeadMeta,
    save_head,
    trainable_state,
)
from kairos.laya.metrics import summarize
from kairos.laya.policy import LayaMovePolicy
from kairos.laya.settings import LayaSettings, laya_settings, laya_train_settings
from kairos.laya.state import PACK_VERSION
from kairos.laya.training import (
    PreparedRow,
    acceptable_set_loss,
    fit_set_temperature,
    forward_logits,
    mean_set_log_loss,
    pair_accuracy,
    pairwise_loss,
    predict_probabilities,
    prepare_row,
)
from kairos.logging_conf import setup_logging

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse input file paths (hyperparameters live in ``LAYA_TRAIN_*`` settings).

    Returns:
        Parsed arguments.

    Raises:
        SystemExit: On invalid arguments (argparse behavior).
    """
    parser = argparse.ArgumentParser(description="Train a Laya move-selection head.")
    parser.add_argument("--examples", type=Path, required=True, help="MoveExample JSONL")
    parser.add_argument("--judgments", type=Path, help="PairwiseJudgment JSONL (optional)")
    return parser.parse_args()


def _freeze_encoder(policy: LayaMovePolicy) -> list[torch.nn.Parameter]:
    """Freeze everything except the head parameters and return the trainable ones.

    Args:
        policy: A loaded policy on the base checkpoint.

    Returns:
        The parameters the optimizer should update.

    Raises:
        TrainingError: If no parameter matches the trainable prefixes.
    """
    trainable = []
    for name, param in policy.agent.model.named_parameters():
        param.requires_grad = name.startswith(TRAINABLE_PREFIXES)
        if param.requires_grad:
            trainable.append(param)
    if not trainable:
        raise TrainingError("no head parameters found; laya model layout changed?")
    count = sum(p.numel() for p in trainable)
    logger.info("training %d head parameters (%.1fM); encoder frozen", count, count / 1e6)
    return trainable


def _set_train_mode(policy: LayaMovePolicy, training: bool) -> None:
    """Put the head in train/eval mode while the frozen encoder stays in eval.

    Args:
        policy: A loaded policy.
        training: Whether the head should apply dropout.

    Raises:
        AttributeError: If the model lacks the expected submodules.
    """
    model = policy.agent.model
    model.eval()
    if training:
        for name in ("head", "type_emb", "scorer"):
            module = getattr(model, name, None)
            if module is not None:
                module.train()


def _evaluate(
    policy: LayaMovePolicy,
    examples: list[MoveExample],
    judgments: dict[str, list[PairwiseJudgment]],
    batch_size: int,
    *,
    temperature: bool,
) -> dict[str, float | None]:
    """Score a split with canonical slot order.

    Args:
        policy: A loaded policy.
        examples: The split.
        judgments: Example id -> its pairwise judgments.
        batch_size: Rows per forward pass.
        temperature: Apply the fitted choice temperature.

    Returns:
        Screening metrics plus ``set_log_loss`` and ``pair_accuracy``.

    Raises:
        TrainingError: If an example cannot be encoded.
    """
    if not examples:
        return {"n": 0.0}
    _set_train_mode(policy, training=False)
    rows = [prepare_row(policy, example, rng=None) for example in examples]
    probs = predict_probabilities(policy, rows, batch_size, temperature=temperature)
    metrics = summarize(probs, examples)
    metrics["set_log_loss"] = mean_set_log_loss(probs, rows)
    metrics["pair_accuracy"] = pair_accuracy(probs, rows, judgments)
    return metrics


def main() -> None:
    """Load labels, train the head with early stopping, fit temperature, save.

    Raises:
        TrainingError: If there are too few training examples or encoding fails.
        kairos.laya.errors.MoveDatasetError: If a label file is invalid.
        kairos.laya.errors.LayaUnavailableError: If Laya cannot be loaded.
        kairos.laya.errors.HeadCheckpointError: If the head cannot be written.
        kairos.config.ConfigError: If settings are invalid.
    """
    setup_logging()
    args = _parse_args()
    train_cfg = laya_train_settings()
    random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    examples = load_examples(args.examples)
    judgment_list = (
        load_judgments(args.judgments, {e.id for e in examples}) if args.judgments else []
    )
    by_example: dict[str, list[PairwiseJudgment]] = defaultdict(list)
    for judgment in judgment_list:
        by_example[judgment.example_id].append(judgment)

    splits = split_by_group_and_time(examples, train_cfg.val_fraction, train_cfg.test_fraction)
    logger.info(
        "splits train=%d val=%d test=%d anchors=%d judgments=%d",
        len(splits.train),
        len(splits.val),
        len(splits.test),
        len(splits.anchors),
        len(judgment_list),
    )
    if len(splits.train) < train_cfg.min_train_examples:
        raise TrainingError(
            f"{len(splits.train)} training examples < LAYA_TRAIN_MIN_EXAMPLES="
            f"{train_cfg.min_train_examples}; label more before training"
        )

    # Always train from the base checkpoint, never on top of a previously trained head.
    base: LayaSettings = laya_settings().model_copy(update={"head_path": None})
    policy = LayaMovePolicy(settings=base)
    policy.load_sync()
    params = _freeze_encoder(policy)
    optimizer = torch.optim.AdamW(
        params, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )

    baseline = _evaluate(policy, splits.val, by_example, train_cfg.batch_size, temperature=True)
    logger.info("base laya val metrics: %s", baseline)

    shuffle_rng = random.Random(train_cfg.seed)
    best_loss = float("inf")
    best_state: dict | None = None
    best_epoch = -1
    stale = 0
    for epoch in range(train_cfg.epochs):
        _set_train_mode(policy, training=True)
        order = list(splits.train)
        shuffle_rng.shuffle(order)
        epoch_loss = 0.0
        for start in range(0, len(order), train_cfg.batch_size):
            rows: list[PreparedRow] = [
                prepare_row(policy, example, rng=shuffle_rng)
                for example in order[start : start + train_cfg.batch_size]
            ]
            logits = forward_logits(policy, rows)
            loss = acceptable_set_loss(logits, rows)
            pair_term = pairwise_loss(logits, rows, by_example)
            if pair_term is not None:
                loss = loss + train_cfg.pairwise_weight * pair_term
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(rows)

        val = _evaluate(policy, splits.val, by_example, train_cfg.batch_size, temperature=False)
        logger.info("epoch %d train_loss=%.4f val=%s", epoch, epoch_loss / len(splits.train), val)
        val_loss = val.get("set_log_loss")
        if val_loss is None:
            # No validation groups: keep the last epoch rather than pretend to early-stop.
            best_state, best_epoch = trainable_state(policy.agent.model), epoch
            continue
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = trainable_state(policy.agent.model)
        else:
            stale += 1
            if stale >= train_cfg.patience:
                logger.info("early stop at epoch %d (best epoch %d)", epoch, best_epoch)
                break

    if best_state is None:
        raise TrainingError("training produced no checkpoint")
    policy.agent.model.load_state_dict(best_state, strict=False)
    _set_train_mode(policy, training=False)

    if splits.val:
        val_rows = [prepare_row(policy, example, rng=None) for example in splits.val]
        fitted = fit_set_temperature(policy, val_rows, train_cfg.batch_size)
        logger.info("fitted choice temperature on val: %s", fitted)

    metrics = {
        "best_epoch": best_epoch,
        "base_val": baseline,
        "val": _evaluate(policy, splits.val, by_example, train_cfg.batch_size, temperature=True),
        "test": _evaluate(policy, splits.test, by_example, train_cfg.batch_size, temperature=True),
        "anchors": _evaluate(
            policy, splits.anchors, by_example, train_cfg.batch_size, temperature=True
        ),
    }
    logger.info("final metrics: %s", metrics)

    import laya

    staging = train_cfg.output_dir / "_staging"
    meta = save_head(
        policy.agent.model,
        staging,
        HeadMeta(
            base_model_id=base.model_id,
            base_subfolder=base.subfolder,
            base_revision=getattr(policy.agent, "revision", None),
            laya_version=laya.__version__,
            question_hash=policy.question.content_hash,
            pack_version=PACK_VERSION,
            max_len=base.max_len,
            head_max_len=base.head_max_len,
            data_hash=data_hash(examples, judgment_list),
            counts={
                "train": len(splits.train),
                "val": len(splits.val),
                "test": len(splits.test),
                "anchors": len(splits.anchors),
                "judgments": len(judgment_list),
            },
            metrics=metrics,
        ),
    )
    policy.agent.save_calibration(str(staging / CALIBRATION_FILE))
    final_dir = train_cfg.output_dir / meta.version
    if final_dir.exists():
        shutil.rmtree(staging)
        logger.info("identical head already saved at %s", final_dir)
    else:
        staging.rename(final_dir)
    logger.info("head %s ready: set LAYA_HEAD_PATH=%s", meta.version, final_dir.resolve())


if __name__ == "__main__":
    main()
