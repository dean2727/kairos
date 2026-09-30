"""Head-only checkpoints: save and load the trained decision head on a pinned base.

A head is the only part training changes (the encoder stays frozen), so it is
saved alone: ``head.safetensors`` (~100 MB), ``head_meta.json`` (what it was
trained on and for), and optionally Laya's ``calibration.json`` temperatures.
The version is a content hash of the weights file, so every trace that carries
it is attributable to exactly one head, and rollback is a settings change.

A head refuses to load onto a different base checkpoint, question wording, or
state layout than it was trained on: the same weights read different inputs as
different evidence.
"""

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kairos.laya.errors import HeadCheckpointError

logger = logging.getLogger(__name__)

HEAD_WEIGHTS_FILE = "head.safetensors"
HEAD_META_FILE = "head_meta.json"
CALIBRATION_FILE = "calibration.json"

# Parameter-name prefixes of Laya's DecisionModel that head-only training updates.
# ``act_head`` (escalation) is excluded: its output is documented as unusable and never read.
TRAINABLE_PREFIXES = ("head.", "type_emb.", "scorer.")


class HeadMeta(BaseModel):
    """What a head was trained on, for, and how it scored.

    Attributes:
        version: sha256 of ``head.safetensors`` (first 16 hex chars).
        base_model_id: Laya checkpoint the head sits on.
        base_subfolder: Checkpoint subfolder, if any.
        base_revision: Resolved Hub commit of the base, if known.
        laya_version: ``laya`` package version used for training.
        question_hash: Content hash of the move question it was trained with.
        pack_version: State layout it was trained with.
        max_len: Token budget used in training.
        head_max_len: Question/option budget used in training.
        trained_at: When the run finished.
        data_hash: Content hash of the examples + judgments used.
        counts: Split sizes and pairwise-judgment counts.
        metrics: Validation/test metrics at the saved epoch.
    """

    model_config = ConfigDict(frozen=True)

    version: str = ""
    base_model_id: str
    base_subfolder: str | None
    base_revision: str | None
    laya_version: str
    question_hash: str
    pack_version: str
    max_len: int
    head_max_len: int
    trained_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data_hash: str
    counts: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)


def _file_hash(path: Path) -> str:
    """Hash a file's bytes in chunks.

    Args:
        path: File to hash.

    Returns:
        First 16 hex chars of its sha256.

    Raises:
        OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def trainable_state(model: Any) -> dict:
    """Collect the head parameters head-only training updates.

    Args:
        model: Laya's ``DecisionModel`` (a ``torch.nn.Module``).

    Returns:
        Parameter name -> detached CPU tensor, for the trainable prefixes only.

    Raises:
        AttributeError: If ``model`` is not a torch module.
    """
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if name.startswith(TRAINABLE_PREFIXES)
    }


def save_head(model: Any, out_dir: Path, meta: HeadMeta) -> HeadMeta:
    """Write a head checkpoint and stamp its content-hash version.

    Args:
        model: The trained ``DecisionModel``.
        out_dir: Directory to write into (created if missing).
        meta: Metadata without a version; the version is filled in here.

    Returns:
        The metadata as written, including ``version``.

    Raises:
        HeadCheckpointError: If the files cannot be written (wraps ``OSError``)
            or ``safetensors`` is not installed.
    """
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise HeadCheckpointError("safetensors missing; run `uv sync --group laya`") from exc

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / HEAD_WEIGHTS_FILE
        save_file(trainable_state(model), str(weights_path))
        stamped = meta.model_copy(update={"version": _file_hash(weights_path)})
        (out_dir / HEAD_META_FILE).write_text(stamped.model_dump_json(indent=2), encoding="utf-8")
    except OSError as exc:
        logger.exception("failed to write head checkpoint to %s", out_dir)
        raise HeadCheckpointError(f"cannot write head to {out_dir}: {exc}") from exc
    logger.info("saved laya head version=%s to %s", stamped.version, out_dir)
    return stamped


def read_head_meta(head_dir: Path) -> HeadMeta:
    """Read and validate a head's metadata without touching its weights.

    Args:
        head_dir: The head checkpoint directory.

    Returns:
        The validated :class:`HeadMeta`.

    Raises:
        HeadCheckpointError: If the metadata file is missing or malformed.
    """
    path = head_dir / HEAD_META_FILE
    try:
        return HeadMeta.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.exception("head metadata unreadable at %s", path)
        raise HeadCheckpointError(f"head metadata unreadable at {path}: {exc}") from exc


def check_compatible(
    meta: HeadMeta,
    *,
    base_model_id: str,
    base_subfolder: str | None,
    question_hash: str,
    pack_version: str,
) -> None:
    """Refuse a head trained for different inputs than the ones it would score.

    Args:
        meta: The head's metadata.
        base_model_id: Base checkpoint currently loaded.
        base_subfolder: Its subfolder.
        question_hash: Hash of the move question currently loaded.
        pack_version: Current state layout version.

    Raises:
        HeadCheckpointError: On any mismatch, naming the field.
    """
    expected = {
        "base_model_id": (meta.base_model_id, base_model_id),
        "base_subfolder": (meta.base_subfolder, base_subfolder),
        "question_hash": (meta.question_hash, question_hash),
        "pack_version": (meta.pack_version, pack_version),
    }
    mismatched = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    if mismatched:
        detail = ", ".join(f"{name}: head={h!r} now={n!r}" for name, (h, n) in mismatched.items())
        raise HeadCheckpointError(f"head {meta.version} was trained for other inputs ({detail})")


def load_head_weights(model: Any, head_dir: Path, expected_version: str) -> None:
    """Load head weights onto a base model, verifying the content hash first.

    Args:
        model: Laya's ``DecisionModel`` with the base weights already loaded.
        head_dir: The head checkpoint directory.
        expected_version: The version recorded in its metadata.

    Raises:
        HeadCheckpointError: If the file is missing, its hash does not match the
            metadata, or its keys are not exactly head parameters of this model.
    """
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise HeadCheckpointError("safetensors missing; run `uv sync --group laya`") from exc

    weights_path = head_dir / HEAD_WEIGHTS_FILE
    try:
        actual = _file_hash(weights_path)
        weights = load_file(str(weights_path))
    except OSError as exc:
        logger.exception("head weights unreadable at %s", weights_path)
        raise HeadCheckpointError(f"head weights unreadable at {weights_path}: {exc}") from exc
    if actual != expected_version:
        raise HeadCheckpointError(
            f"head weights hash {actual} does not match metadata version {expected_version}"
        )
    if not all(name.startswith(TRAINABLE_PREFIXES) for name in weights):
        raise HeadCheckpointError("head file contains non-head parameters")

    result = model.load_state_dict(weights, strict=False)
    if result.unexpected_keys:
        raise HeadCheckpointError(f"head keys not in model: {result.unexpected_keys[:5]}")
    missing_head = [k for k in result.missing_keys if k.startswith(TRAINABLE_PREFIXES)]
    if missing_head:
        raise HeadCheckpointError(f"head file lacks parameters: {missing_head[:5]}")
