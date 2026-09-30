"""Operationally tunable settings for the Laya candidate and its head training.

Two groups, so scoring never validates training knobs and vice versa. Both read
the process environment and, if present, ``.env`` at the repo root or ``api/``.
"""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so scripts run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


def _blank_is_unset(value: object) -> object:
    """Treat a blank ``.env`` value as absent rather than as an empty string.

    Args:
        value: The raw environment value.

    Returns:
        ``None`` for a blank string, otherwise the value unchanged.

    Raises:
        TypeError: Never; non-strings pass through untouched.
    """
    return None if isinstance(value, str) and not value.strip() else value


class LayaSettings(BaseSettings):
    """Which Laya checkpoint to load, where, and with what token budgets.

    The default is the ``typed-decisions`` checkpoint because it was trained with a
    1,024-token context; the 512-token English root leaves too little room for a
    multi-turn excerpt once six option descriptions take their share.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    model_id: str = Field("convaiinnovations/laya", validation_alias="LAYA_MODEL_ID")
    subfolder: str | None = Field("typed-decisions", validation_alias="LAYA_SUBFOLDER")
    # Pin a Hub commit so a silent upstream re-upload cannot change what a head was trained on.
    revision: str | None = Field(None, validation_alias="LAYA_REVISION")
    device: str | None = Field(None, validation_alias="LAYA_DEVICE")
    max_len: int = Field(1024, ge=128, validation_alias="LAYA_MAX_LEN")
    head_max_len: int = Field(256, ge=64, validation_alias="LAYA_HEAD_MAX_LEN")
    head_path: Path | None = Field(None, validation_alias="LAYA_HEAD_PATH")

    @field_validator("subfolder", "revision", "device", "head_path", mode="before")
    @classmethod
    def _blank_optional(cls, value: object) -> object:
        """Let a blank value in ``.env`` fall back to the field default.

        Args:
            value: The raw environment value.

        Returns:
            ``None`` for a blank string, otherwise the value unchanged.

        Raises:
            TypeError: Never; see :func:`_blank_is_unset`.
        """
        return _blank_is_unset(value)

    @property
    def state_token_budget(self) -> int:
        """Tokens left for the serialized state after the question and special tokens.

        Mirrors ``laya.common.build_sequence``: [CLS] question [SEP] options [SEP]
        state [SEP], where question + options share ``head_max_len``.

        Returns:
            The state budget in tokens (never negative).

        Raises:
            TypeError: Never; both fields are validated ints.
        """
        return max(0, self.max_len - self.head_max_len - 4)


class LayaTrainSettings(BaseSettings):
    """Knobs for a head-only training run (encoder frozen).

    Defaults follow the two public head fine-tunes this plan leans on: head
    learning rate 1e-4 (the Sev study) and ~8 epochs (the stop-completion judge),
    with early stopping because Kairos label sets start far smaller than theirs.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    epochs: int = Field(8, ge=1, validation_alias="LAYA_TRAIN_EPOCHS")
    learning_rate: float = Field(1e-4, gt=0.0, validation_alias="LAYA_TRAIN_LR")
    weight_decay: float = Field(0.01, ge=0.0, validation_alias="LAYA_TRAIN_WEIGHT_DECAY")
    batch_size: int = Field(8, ge=1, validation_alias="LAYA_TRAIN_BATCH_SIZE")
    pairwise_weight: float = Field(0.5, ge=0.0, validation_alias="LAYA_TRAIN_PAIRWISE_WEIGHT")
    patience: int = Field(2, ge=1, validation_alias="LAYA_TRAIN_PATIENCE")
    seed: int = Field(0, validation_alias="LAYA_TRAIN_SEED")
    val_fraction: float = Field(0.2, gt=0.0, lt=0.5, validation_alias="LAYA_TRAIN_VAL_FRACTION")
    test_fraction: float = Field(0.2, gt=0.0, lt=0.5, validation_alias="LAYA_TRAIN_TEST_FRACTION")
    min_train_examples: int = Field(30, ge=1, validation_alias="LAYA_TRAIN_MIN_EXAMPLES")
    output_dir: Path = Field(Path("artifacts/laya_heads"), validation_alias="LAYA_HEAD_OUTPUT_DIR")


@lru_cache
def laya_settings() -> LayaSettings:
    """Load and cache the Laya scoring settings.

    Returns:
        Validated settings (every field has a default).

    Raises:
        ConfigError: If a provided override fails validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return LayaSettings()
    except Exception as exc:
        logger.exception("laya settings failed validation")
        raise ConfigError(f"laya settings invalid: {exc}") from exc


@lru_cache
def laya_train_settings() -> LayaTrainSettings:
    """Load and cache the head-training settings.

    Returns:
        Validated settings (every field has a default).

    Raises:
        ConfigError: If a provided override fails validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return LayaTrainSettings()
    except Exception as exc:
        logger.exception("laya training settings failed validation")
        raise ConfigError(f"laya training settings invalid: {exc}") from exc
