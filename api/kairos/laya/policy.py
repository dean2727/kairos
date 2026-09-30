"""``LayaMovePolicy``: score the gate's feasible moves for one evidence packet.

Offline candidate (plan 001, Stages 0-1). Loading and scoring run in a worker
thread (``asyncio.to_thread``) so a CPU forward pass never blocks an event
loop. ``laya``/``torch`` are imported lazily; install them with
``uv sync --group laya``.

Only the move probabilities are read. Laya's ``act_probability`` escalation
output is documented upstream as saturated and is deliberately ignored.
"""

import asyncio
import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from kairos.laya.errors import LayaPredictError, LayaUnavailableError
from kairos.laya.head import (
    CALIBRATION_FILE,
    check_compatible,
    load_head_weights,
    read_head_meta,
)
from kairos.laya.question import QUESTION_ID, MoveQuestion, for_arms, move_question, validate_arms
from kairos.laya.settings import LayaSettings, laya_settings
from kairos.laya.state import PACK_VERSION, MovePacket, PackedState, pack_state

logger = logging.getLogger(__name__)


class MoveScores(BaseModel):
    """Laya's verdict for one turn.

    Attributes:
        probabilities: Feasible move -> probability (sums to ~1).
        top_arm: Highest-probability move.
        head_version: Content hash of the trained head, or ``None`` for base Laya.
        question_hash: Version of the move question used.
        pack_version: State layout used.
        input_tokens: Tokens Laya reported consuming.
        latency_ms: Wall time of pack + forward.
        dropped_turns: Prior turns dropped to fit the budget.
        current_turn_truncated: Whether the current turn itself lost its middle.
    """

    model_config = ConfigDict(frozen=True)

    probabilities: dict[str, float]
    top_arm: str
    head_version: str | None
    question_hash: str
    pack_version: str
    input_tokens: int
    latency_ms: float
    dropped_turns: int = 0
    current_turn_truncated: bool = False


class LayaMovePolicy:
    """Holds one loaded Laya agent (optionally with a trained head) and scores turns.

    State-focused, hence a class: the loaded weights, question, and head version
    live here for the life of the process.
    """

    def __init__(
        self, settings: LayaSettings | None = None, question: MoveQuestion | None = None
    ) -> None:
        """Configure without loading; call :meth:`load` or :meth:`load_sync` next.

        Args:
            settings: Laya settings override; defaults to the environment.
            question: Move question override; defaults to the packaged file.

        Raises:
            kairos.config.ConfigError: If default settings fail validation.
            kairos.laya.errors.MoveQuestionError: If the default question is invalid.
        """
        self._settings = settings if settings is not None else laya_settings()
        self._question = question if question is not None else move_question()
        self._agent: Any = None
        self._head_version: str | None = None
        # Concurrent eval tasks may all call load(); only the first should pay for it.
        self._load_lock = threading.Lock()

    @property
    def settings(self) -> LayaSettings:
        """The settings this policy loaded with."""
        return self._settings

    @property
    def question(self) -> MoveQuestion:
        """The move question this policy scores with."""
        return self._question

    @property
    def head_version(self) -> str | None:
        """Content hash of the loaded head, or ``None`` for base Laya."""
        return self._head_version

    @property
    def agent(self) -> Any:
        """The underlying ``laya.Agent`` (training needs its model and tokenizer).

        Raises:
            LayaUnavailableError: If the policy has not been loaded.
        """
        if self._agent is None:
            raise LayaUnavailableError("LayaMovePolicy used before load()")
        return self._agent

    def load_sync(self) -> None:
        """Load the base checkpoint and, if configured, the trained head.

        Raises:
            LayaUnavailableError: If ``laya`` is not installed or the checkpoint
                cannot be downloaded/loaded (wraps ``ImportError``/``OSError``/
                ``ValueError``).
            kairos.laya.errors.HeadCheckpointError: If the configured head is
                missing, corrupt, or trained for different inputs.
        """
        with self._load_lock:
            if self._agent is None:
                self._load_locked()

    def _load_locked(self) -> None:
        """Do the actual load; the caller holds ``_load_lock``.

        Raises:
            LayaUnavailableError: See :meth:`load_sync`.
            kairos.laya.errors.HeadCheckpointError: See :meth:`load_sync`.
        """
        try:
            import laya
        except ImportError as exc:
            raise LayaUnavailableError(
                "laya is not installed; run `cd api && uv sync --group laya`"
            ) from exc

        cfg = self._settings
        started = time.perf_counter()
        try:
            agent = laya.load(
                cfg.model_id, device=cfg.device, subfolder=cfg.subfolder, revision=cfg.revision
            )
        except (OSError, ValueError, RuntimeError) as exc:
            logger.exception("laya checkpoint failed to load: %s/%s", cfg.model_id, cfg.subfolder)
            raise LayaUnavailableError(f"cannot load laya checkpoint: {exc}") from exc

        if cfg.head_path is not None:
            meta = read_head_meta(cfg.head_path)
            check_compatible(
                meta,
                base_model_id=cfg.model_id,
                base_subfolder=cfg.subfolder,
                question_hash=self._question.content_hash,
                pack_version=PACK_VERSION,
            )
            load_head_weights(agent.model, cfg.head_path, meta.version)
            calibration = cfg.head_path / CALIBRATION_FILE
            if calibration.exists():
                agent.load_calibration(str(calibration))
            agent.model.eval()
            self._head_version = meta.version

        self._agent = agent
        logger.info(
            "laya loaded model=%s subfolder=%s revision=%s device=%s head=%s load_ms=%.0f",
            cfg.model_id,
            cfg.subfolder,
            getattr(agent, "revision", None),
            agent.device,
            self._head_version,
            (time.perf_counter() - started) * 1000.0,
        )

    async def load(self) -> None:
        """Async wrapper for :meth:`load_sync`, off the event loop.

        Raises:
            LayaUnavailableError: See :meth:`load_sync`.
            kairos.laya.errors.HeadCheckpointError: See :meth:`load_sync`.
        """
        await asyncio.to_thread(self.load_sync)

    def count_tokens(self, text: str) -> int:
        """Count tokens exactly as Laya will when it encodes the state.

        Args:
            text: Serialized state text.

        Returns:
            Token count without special tokens.

        Raises:
            LayaUnavailableError: If the policy has not been loaded.
        """
        from laya.common import encode_text

        return len(encode_text(self.agent.tok, text, add_special_tokens=False)["input_ids"])

    def pack(self, packet: MovePacket) -> PackedState:
        """Pack a packet into this policy's state budget.

        Args:
            packet: The evidence packet.

        Returns:
            The packed state.

        Raises:
            kairos.laya.errors.StatePackError: If the current turn cannot fit.
            LayaUnavailableError: If the policy has not been loaded.
        """
        return pack_state(packet, self.count_tokens, self._settings.state_token_budget)

    def score_sync(self, packet: MovePacket, feasible_arms: Sequence[str]) -> MoveScores:
        """Score the feasible moves for one packet (blocking).

        Args:
            packet: The evidence packet.
            feasible_arms: Arms the constitution gate left available.

        Returns:
            The :class:`MoveScores`.

        Raises:
            LayaPredictError: If the forward pass fails or returns an unusable answer.
            kairos.laya.errors.MoveQuestionError: If ``feasible_arms`` is invalid.
            kairos.laya.errors.StatePackError: If the packet cannot be packed.
            LayaUnavailableError: If the policy has not been loaded.
        """
        arms = validate_arms(feasible_arms)
        started = time.perf_counter()
        packed = self.pack(packet)

        if len(arms) == 1:
            probabilities, tokens = {arms[0]: 1.0}, 0
        else:
            definition = for_arms(self._question, arms)
            try:
                result = self.agent.predict(
                    packed.state,
                    {QUESTION_ID: definition},
                    max_len=self._settings.max_len,
                    head_max_len=self._settings.head_max_len,
                )
                answer = result["answers"][QUESTION_ID]
                probabilities = {arm: float(answer["probabilities"][arm]) for arm in arms}
                tokens = int(result.get("usage", {}).get("input_tokens", 0))
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                logger.exception("laya predict failed")
                raise LayaPredictError(f"laya predict failed: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        top = max(probabilities, key=lambda arm: probabilities[arm])
        logger.info(
            "laya score head=%s arms=%d top=%s p=%.3f input_tokens=%d latency_ms=%.1f dropped=%d",
            self._head_version,
            len(arms),
            top,
            probabilities[top],
            tokens,
            latency_ms,
            packed.dropped_turns,
        )
        return MoveScores(
            probabilities=probabilities,
            top_arm=top,
            head_version=self._head_version,
            question_hash=self._question.content_hash,
            pack_version=PACK_VERSION,
            input_tokens=tokens,
            latency_ms=latency_ms,
            dropped_turns=packed.dropped_turns,
            current_turn_truncated=packed.current_turn_truncated,
        )

    async def score(self, packet: MovePacket, feasible_arms: Sequence[str]) -> MoveScores:
        """Async wrapper for :meth:`score_sync`, off the event loop.

        Args:
            packet: The evidence packet.
            feasible_arms: Arms the constitution gate left available.

        Returns:
            The :class:`MoveScores`.

        Raises:
            LayaPredictError: See :meth:`score_sync`.
            kairos.laya.errors.MoveQuestionError: See :meth:`score_sync`.
            kairos.laya.errors.StatePackError: See :meth:`score_sync`.
            LayaUnavailableError: See :meth:`score_sync`.
        """
        return await asyncio.to_thread(self.score_sync, packet, feasible_arms)
