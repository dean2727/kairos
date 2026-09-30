"""The evidence packet Laya scores, and a token-budgeted packer for it.

The packet is memory-free on purpose: excerpt plus optional reader features,
never facts, traits, or narrative. Personalization stays in theta, where it is
inspectable; a shared model conditioned on traits would reopen the
closeness-communication side door that tiered interpretation guards.

Packing never drops the current turn. The public stop-completion fine-tune
found default truncation silently cutting exactly the part that mattered, so
the packer drops oldest context first and reports everything it dropped.
"""

import json
import logging
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kairos.laya.errors import StatePackError

logger = logging.getLogger(__name__)

# Bump whenever the packed layout changes; heads trained on another layout refuse to load.
PACK_VERSION = "v1"

# The smallest current-turn remnant worth scoring; below this the packet is refused.
_MIN_CURRENT_CHARS = 40
_ELLIPSIS = " … "


class Turn(BaseModel):
    """One prior turn of the excerpt."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    text: str


class MovePacket(BaseModel):
    """Everything a move-selection candidate may see for one turn.

    Attributes:
        current_turn: The user's turn the move answers. Never dropped.
        prior_turns: Earlier raw turns, oldest first.
        summary: Short summary of everything before ``prior_turns``.
        stakes: Calibrated stakes reading in [0, 1], when a reader produced one.
        u_evidence: Memory-free interpretation scatter, when measured.
    """

    model_config = ConfigDict(frozen=True)

    current_turn: str = Field(min_length=1)
    prior_turns: list[Turn] = Field(default_factory=list)
    summary: str | None = None
    stakes: float | None = Field(None, ge=0.0, le=1.0)
    u_evidence: float | None = None


class PackedState(BaseModel):
    """A packed state plus a record of what packing removed.

    Attributes:
        state: The dict handed to Laya (serialized by Laya as JSON).
        tokens: Token count of the serialized state.
        dropped_turns: Oldest prior turns dropped to fit.
        summary_truncated: Whether the summary was shortened or removed.
        current_turn_truncated: Whether the current turn lost its middle.
    """

    model_config = ConfigDict(frozen=True)

    state: dict
    tokens: int
    dropped_turns: int = 0
    summary_truncated: bool = False
    current_turn_truncated: bool = False


def _render(packet: MovePacket, current: str, turns: list[Turn], summary: str | None) -> dict:
    """Lay out one candidate state, most important evidence first.

    Current turn first, then signals, then prior turns newest-first, then the
    summary: if anything downstream ever truncates from the right, it loses the
    oldest context rather than the turn being decided.

    Args:
        packet: The source packet (for reader signals).
        current: The current-turn text to use.
        turns: Prior turns still included, oldest first.
        summary: The summary text still included, if any.

    Returns:
        The state dict.

    Raises:
        TypeError: Never; all inputs are validated models/strings.
    """
    state: dict = {"current_user_turn": current}
    signals = {
        name: round(value, 2)
        for name, value in (("stakes", packet.stakes), ("u_evidence", packet.u_evidence))
        if value is not None
    }
    if signals:
        state["signals"] = signals
    if turns:
        state["recent_turns"] = [{"role": t.role, "text": t.text} for t in reversed(turns)]
    if summary:
        state["earlier_summary"] = summary
    return state


def _middle_cut(text: str, keep_chars: int) -> str:
    """Shorten text by removing its middle, keeping the opening and the ending.

    Args:
        text: The text to shorten.
        keep_chars: Characters to keep in total.

    Returns:
        The shortened text with an ellipsis where the middle was.

    Raises:
        ValueError: Never; negative budgets clamp to zero.
    """
    keep = max(0, keep_chars)
    if len(text) <= keep:
        return text
    head = keep // 2
    return text[:head] + _ELLIPSIS + text[len(text) - (keep - head) :]


def serialize(state: dict) -> str:
    """Serialize a state exactly as Laya does before tokenizing it.

    Args:
        state: The state dict.

    Returns:
        JSON text (``ensure_ascii=False``, matching ``laya.common.serialize_state``).

    Raises:
        TypeError: If the state holds a non-JSON value (never, for packed states).
    """
    return json.dumps(state, ensure_ascii=False)


def pack_state(packet: MovePacket, count_tokens: Callable[[str], int], budget: int) -> PackedState:
    """Fit a packet into a token budget without ever dropping the current turn.

    Order of sacrifice: oldest prior turns, then the summary (halved, then
    removed), then the middle of the current turn as a last resort.

    Args:
        packet: The evidence packet.
        count_tokens: Token counter for serialized text (the Laya tokenizer).
        budget: Maximum tokens for the serialized state.

    Returns:
        The :class:`PackedState` and what was removed to fit.

    Raises:
        StatePackError: If even a minimal current-turn remnant cannot fit.
    """
    turns = list(packet.prior_turns)
    summary = packet.summary
    current = packet.current_turn
    dropped = 0
    summary_cut = False
    current_cut = False

    while True:
        state = _render(packet, current, turns, summary)
        tokens = count_tokens(serialize(state))
        if tokens <= budget:
            break
        if turns:
            turns.pop(0)
            dropped += 1
        elif summary:
            summary_cut = True
            summary = _middle_cut(summary, len(summary) // 2) if len(summary) > 80 else None
        elif len(current) > _MIN_CURRENT_CHARS + len(_ELLIPSIS):
            current_cut = True
            # Shrink in proportion to the overshoot; the min() keeps each pass strictly shorter.
            target = int(len(current) * budget / tokens) - 8
            keep = max(_MIN_CURRENT_CHARS, min(target, len(current) - len(_ELLIPSIS) - 1))
            current = _middle_cut(current, keep)
        else:
            raise StatePackError(
                f"current turn cannot fit in {budget} tokens even after removing all context"
            )

    if dropped or summary_cut or current_cut:
        logger.debug(
            "packed state: dropped_turns=%d summary_truncated=%s current_turn_truncated=%s",
            dropped,
            summary_cut,
            current_cut,
        )
    return PackedState(
        state=state,
        tokens=tokens,
        dropped_turns=dropped,
        summary_truncated=summary_cut,
        current_turn_truncated=current_cut,
    )
