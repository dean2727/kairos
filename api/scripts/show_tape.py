"""Read the turn tape back out of the database (N11 / M2).

The M2 milestone is a real conversation producing inspectable trace rows, so
this is how they get inspected: one block per turn, newest session first, with
the features the readers measured, the arms the gate allowed, the draws, the
move that won, what the model said, and the in-session signals that followed.

    cd api && uv run python scripts/show_tape.py                 # newest session
    cd api && uv run python scripts/show_tape.py --sessions 3
    cd api && uv run python scripts/show_tape.py --user <uuid>
    cd api && uv run python scripts/show_tape.py --json          # for jq

With no ``--user``, the user with the most recent turn is chosen, which is the
one you just talked to.
"""

import argparse
import asyncio
import json
import logging
import sys
import uuid
from collections.abc import Iterable, Sequence

from sqlalchemy import select

from kairos.db.engine import build_engine, build_session_factory
from kairos.db.orm import TraceRow
from kairos.logging_conf import setup_logging
from kairos.models import HOLD_SILENCE, DecisionKind, FeatureValue, Signal, Trace
from kairos.repository import PostgresRepository, Repository, RepositoryError

logger = logging.getLogger(__name__)

_RULE = "─" * 78


class TapeError(Exception):
    """Base error for reading the tape."""


class NoTapeError(TapeError):
    """Raised when there is no conversation on record to show."""


async def _latest_user(sessions) -> uuid.UUID:
    """Find whoever spoke most recently.

    Reaching past the repository is deliberate and contained: "whose tape is
    newest" is an operator question, not a question the application asks, so it
    does not earn a place in the repository contract.

    Args:
        sessions: Async session factory for the database.

    Returns:
        The user id with the most recent trace row.

    Raises:
        NoTapeError: If no turn has ever been recorded.
        RepositoryError: On connection failure.
    """
    async with sessions() as session:
        row = await session.execute(
            select(TraceRow.user_id).order_by(TraceRow.created_at.desc()).limit(1)
        )
        user_id = row.scalar_one_or_none()
    if user_id is None:
        raise NoTapeError("no turns on record yet — have a conversation first")
    return user_id


def _sessions_in_order(traces: Sequence[Trace], limit: int) -> list[uuid.UUID]:
    """List session ids newest-first, capped at ``limit``.

    Args:
        traces: Traces for one user, newest first.
        limit: How many sessions to keep.

    Returns:
        Session ids in the order their newest turn was recorded.

    Raises:
        ValueError: If ``limit`` is not positive.
    """
    if limit < 1:
        raise ValueError(f"--sessions must be positive: {limit}")
    ordered: list[uuid.UUID] = []
    for trace in traces:
        if trace.session_id not in ordered:
            ordered.append(trace.session_id)
    return ordered[:limit]


def _format_features(features: dict[str, FeatureValue]) -> str:
    """Render feature readings as value/reliability pairs.

    Args:
        features: The turn's features.

    Returns:
        One line of ``name=value~reliability`` pairs, or a dash when empty.

    Raises:
        TypeError: If a reading is not a :class:`FeatureValue`.
    """
    if not features:
        return "—"
    return "  ".join(
        f"{name}={reading.value:+.2f}~{reading.reliability:.2f}"
        for name, reading in sorted(features.items())
    )


def _format_draws(draws: dict[str, float], winner: str | None) -> str:
    """Render the Thompson draws, marking the one that won.

    Args:
        draws: Draw per arm.
        winner: The arm that was chosen, if any.

    Returns:
        Draws highest-first, the winner starred, or a dash when empty.

    Raises:
        TypeError: If a draw is not numeric.
    """
    if not draws:
        return "—"
    ranked = sorted(draws.items(), key=lambda item: item[1], reverse=True)
    return "  ".join(f"{'*' if arm == winner else ''}{arm}={value:+.3f}" for arm, value in ranked)


def _print_turn(trace: Trace, signals: Iterable[Signal]) -> None:
    """Print one turn's block.

    Args:
        trace: The turn's trace row.
        signals: Signals attached to that turn.

    Raises:
        TypeError: If the trace carries values that cannot be formatted.
    """
    total_ms = trace.stage_latency_ms.get("total")
    timing = "" if total_ms is None else f"  decided in {total_ms:.1f}ms"
    kind = "" if trace.decision_kind is DecisionKind.UTTERANCE else f"  [{trace.decision_kind}]"
    print(f"\nturn {trace.turn_index}  {trace.created_at:%H:%M:%S}{timing}{kind}")
    print(f"  you      {trace.transcript or '—'}")
    print(f"  move     {trace.chosen_arm or '—'}  (of {len(trace.gated_arms)} allowed)")
    print(f"  draws    {_format_draws(trace.draws, trace.chosen_arm)}")
    print(f"  raw      {_format_features(trace.raw_features)}")
    print(f"  calib    {_format_features(trace.calibrated_features)}")
    silent = "— (held silence)" if trace.chosen_arm == HOLD_SILENCE else "— (no response recorded)"
    print(f"  kairos   {trace.response or silent}")
    reported = list(signals)
    if reported:
        print("  signals  " + "  ".join(_signal_summary(signal) for signal in reported))


def _signal_summary(signal: Signal) -> str:
    """Summarize one behavioral signal in a few characters.

    Args:
        signal: The signal to summarize.

    Returns:
        The detector name with its payload's numbers, if it carries any.

    Raises:
        TypeError: If the payload is not a mapping.
    """
    numbers = "/".join(
        f"{value:.0f}" for value in signal.payload.values() if isinstance(value, int | float)
    )
    return f"{signal.detector}({numbers})" if numbers else signal.detector


async def _collect(
    repo: Repository, user_id: uuid.UUID, *, session_limit: int, turn_limit: int
) -> list[tuple[Trace, list[Signal]]]:
    """Gather the turns to show, oldest first within each session.

    Args:
        repo: Repository to read through.
        user_id: Whose tape to read.
        session_limit: How many recent sessions to include.
        turn_limit: How many recent turns to scan.

    Returns:
        Turns paired with their signals, in conversational order.

    Raises:
        NoTapeError: If this user has no turns on record.
        RepositoryError: On connection failure.
    """
    traces = await repo.get_traces(user_id, limit=turn_limit)
    if not traces:
        raise NoTapeError(f"no turns on record for user {user_id}")
    wanted = set(_sessions_in_order(traces, session_limit))
    chosen = [trace for trace in reversed(traces) if trace.session_id in wanted]
    return [(trace, await repo.get_signals(trace.id)) for trace in chosen]


def _print_tape(user_id: uuid.UUID, turns: Sequence[tuple[Trace, list[Signal]]]) -> None:
    """Print the tape grouped by conversation.

    Args:
        user_id: Whose tape this is.
        turns: Turns with their signals, in conversational order.

    Raises:
        TypeError: If a trace carries values that cannot be formatted.
    """
    print(f"\nuser {user_id}")
    current: uuid.UUID | None = None
    for trace, signals in turns:
        if trace.session_id != current:
            current = trace.session_id
            print(f"\n{_RULE}\nsession {current}  {trace.created_at:%Y-%m-%d %H:%M}\n{_RULE}")
        _print_turn(trace, signals)
    print(f"\n{len(turns)} turn(s) shown.\n")


def _as_json(turns: Sequence[tuple[Trace, list[Signal]]]) -> str:
    """Render the tape as JSON for piping into other tools.

    Args:
        turns: Turns with their signals.

    Returns:
        A JSON array of turn objects.

    Raises:
        TypeError: If a model cannot be serialized.
    """
    return json.dumps(
        [
            {
                "trace": trace.model_dump(mode="json"),
                "signals": [signal.model_dump(mode="json") for signal in signals],
            }
            for trace, signals in turns
        ],
        indent=2,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments to parse; ``sys.argv`` when omitted.

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On a malformed command line.
    """
    parser = argparse.ArgumentParser(description="Show the recorded turn tape.")
    parser.add_argument("--user", type=uuid.UUID, help="user id; defaults to whoever spoke last")
    parser.add_argument("--sessions", type=int, default=1, help="how many recent conversations")
    parser.add_argument("--turns", type=int, default=200, help="how many recent turns to scan")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a report")
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> int:
    """Print the turn tape.

    Args:
        argv: Command-line arguments; ``sys.argv`` when omitted.

    Returns:
        Process exit code: 0 when a tape was printed, 1 when there is none or
        the database could not be read.

    Raises:
        SystemExit: On a malformed command line.
    """
    setup_logging()
    args = _parse_args(argv)
    engine = build_engine()
    sessions = build_session_factory(engine)
    repo = PostgresRepository(sessions)
    try:
        user_id = args.user or await _latest_user(sessions)
        turns = await _collect(repo, user_id, session_limit=args.sessions, turn_limit=args.turns)
        if args.json:
            print(_as_json(turns))
        else:
            _print_tape(user_id, turns)
    except NoTapeError as exc:
        # An empty tape is a state, not a failure; a traceback would only bury it.
        logger.error("nothing to show: %s", exc)
        return 1
    except (TapeError, RepositoryError, ValueError):
        logger.exception("could not read the tape")
        return 1
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
