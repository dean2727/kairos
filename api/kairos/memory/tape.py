"""Render the verbatim tape into numbered chunks a digest prompt can cite.

Each turn gets a stable ``[N]`` label within its chunk so the extraction
model's ``supporting_turns`` map straight back to trace ids — provenance is
never inferred after the fact.
"""

import logging
import uuid
from collections import defaultdict
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from kairos.models import HOLD_SILENCE, DecisionKind, Signal, Trace

logger = logging.getLogger(__name__)


class TapeChunk(BaseModel):
    """One fact-extraction unit: rendered text plus the turn->trace mapping."""

    model_config = ConfigDict(frozen=True)

    text: str
    trace_ids: list[uuid.UUID]
    trace_times: list[datetime]


def _render_turn(index: int, trace: Trace, signals: list[Signal]) -> str:
    """Render one turn of the tape for the extraction prompt.

    Args:
        index: The turn's ``[N]`` label within its chunk.
        trace: The turn's trace row.
        signals: Behavioral signals attached to this trace.

    Returns:
        The rendered turn, one block of lines.

    Raises:
        TypeError: If the trace fields are not the declared types.
    """
    if trace.decision_kind is DecisionKind.ASYNC_RESULT:
        # Nobody spoke on this row, so it must not render as something the user said.
        lines = [f"[{index}] kairos (lookup result): {trace.response or ''}"]
    elif trace.chosen_arm == HOLD_SILENCE:
        # The words are repeated in full on the next turn; here only the pause is news.
        lines = [f"[{index}] kairos held silence after the user said: {trace.transcript}"]
    else:
        lines = [f"[{index}] user: {trace.transcript}"]
        if trace.response:
            arm = trace.chosen_arm or "unknown"
            lines.append(f"    kairos ({arm}): {trace.response}")
    if signals:
        rendered = ", ".join(signal.detector for signal in signals)
        lines.append(f"    signals: {rendered}")
    return "\n".join(lines)


def render_tape_chunks(
    traces: list[Trace], signals: list[Signal], chunk_turns: int
) -> list[TapeChunk]:
    """Split the tape into session-aligned chunks and render each one.

    Args:
        traces: The user's traces, oldest first.
        signals: All the user's signals (grouped here by trace).
        chunk_turns: Maximum turns per chunk; a session boundary always
            starts a new chunk when the current one is already at least
            half full, so sessions are split as rarely as possible.

    Returns:
        Rendered chunks in tape order.

    Raises:
        TypeError: If inputs are not the declared types.
    """
    by_trace: dict[uuid.UUID, list[Signal]] = defaultdict(list)
    for signal in signals:
        by_trace[signal.trace_id].append(signal)

    chunks: list[TapeChunk] = []
    current: list[Trace] = []
    previous_session: uuid.UUID | None = None

    def flush() -> None:
        """Close the current chunk, if it holds anything.

        Raises:
            TypeError: Never; operates on already-validated rows.
        """
        if not current:
            return
        blocks: list[str] = []
        last_session: uuid.UUID | None = None
        for index, trace in enumerate(current):
            if trace.session_id != last_session:
                blocks.append(f"--- session {trace.session_id} ---")
                last_session = trace.session_id
            blocks.append(_render_turn(index, trace, by_trace.get(trace.id, [])))
        chunks.append(
            TapeChunk(
                text="\n".join(blocks),
                trace_ids=[trace.id for trace in current],
                trace_times=[trace.created_at for trace in current],
            )
        )
        current.clear()

    for trace in traces:
        new_session = trace.session_id != previous_session
        if len(current) >= chunk_turns or (new_session and len(current) >= chunk_turns // 2):
            flush()
        current.append(trace)
        previous_session = trace.session_id
    flush()
    return chunks
