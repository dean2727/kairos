"""The one place a command is run for the context plane (plan 003, G2).

Read-only is enforced here by structure, not by intention: a command outside
the allowlist is refused before any process exists. Orca can type into a
terminal and git can rewrite history; neither verb is reachable from this
module, whatever a caller or a model asks for.

The single exception is :func:`send_chat_message`: one message into one Orca
chat, as Dean would type it. It is its own function with its own fixed argument
vector, so no read path can reach it.
"""

import asyncio
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path

from kairos.context.errors import CommandRefusedError, SourceUnavailableError

logger = logging.getLogger(__name__)

# Orca: the command's last word must be one of these (so never `terminal send`).
_ORCA_VERBS = frozenset({"list", "show", "read", "search"})
_ORCA_COMMANDS = frozenset(
    {
        ("terminal", "list"),
        ("terminal", "read"),
        ("worktree", "list"),
        ("agent", "list"),
        ("agent", "read"),
    }
)
_ORCA_FLAGS = frozenset({"--json", "--screen", "--terminal", "--limit", "--worktree"})
_ORCA_VALUE = re.compile(r"^[A-Za-z0-9_:./\-]+$")
_CHAT_ID = re.compile(r"^orca_session_id:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")

# git: only these subcommands, and only arguments of these exact shapes.
_GIT_SUBCOMMANDS = frozenset({"log", "status"})
_GIT_ARGS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^-n$"),
    re.compile(r"^\d{1,3}$"),
    re.compile(r"^--since=[0-9T:+\-Z.]+$"),
    re.compile(r"^--until=[0-9T:+\-Z.]+$"),
    re.compile(r"^--pretty=format:[%a-zA-Z0-9]+$"),
    re.compile(r"^-sb$"),
    re.compile(r"^--porcelain=v1$"),
)


async def _exec(
    argv: Sequence[str],
    *,
    timeout_s: float,
    env: dict[str, str] | None = None,
    answer_on_failure: bool = False,
) -> str:
    """Run one already-vetted command and return its standard output.

    Args:
        argv: The full argument vector; never passed through a shell.
        timeout_s: Seconds before the process is killed.
        env: Extra environment variables for the process.
        answer_on_failure: Return standard output even on a non-zero exit,
            when there is any; for commands that explain a refusal there.

    Returns:
        Standard output, decoded.

    Raises:
        SourceUnavailableError: If the binary is missing, the command fails,
            or it does not finish in time.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, **(env or {})},
        )
    except OSError as exc:
        logger.exception("could not start %s", argv[0])
        raise SourceUnavailableError(f"{argv[0]} is not available") from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
    except TimeoutError as exc:
        process.kill()
        await process.wait()
        logger.exception("%s did not finish within %.1fs", argv[0], timeout_s)
        raise SourceUnavailableError(f"{argv[0]} did not answer in time") from exc
    if process.returncode != 0 and not (answer_on_failure and stdout.strip()):
        detail = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        raise SourceUnavailableError(f"{argv[0]} exited {process.returncode}: {detail[0][:160]}")
    return stdout.decode("utf-8", "replace")


async def run_orca(
    binary: str, command: tuple[str, ...], flags: Sequence[str] = (), *, timeout_s: float
) -> str:
    """Run a read-only Orca command.

    Args:
        binary: The Orca CLI executable.
        command: The command words, for example ``("terminal", "read")``.
        flags: Flags and their values, each checked against the allowlist.
        timeout_s: Seconds before the process is killed.

    Returns:
        The command's standard output.

    Raises:
        CommandRefusedError: If the command or a flag is not on the allowlist.
        SourceUnavailableError: If Orca cannot be reached or fails.
    """
    if command not in _ORCA_COMMANDS or command[-1] not in _ORCA_VERBS:
        raise CommandRefusedError(f"orca {' '.join(command)} is not a read-only command")
    for flag in flags:
        allowed = flag in _ORCA_FLAGS if flag.startswith("--") else bool(_ORCA_VALUE.match(flag))
        if not allowed:
            raise CommandRefusedError(f"orca argument {flag!r} is not allowed")
    return await _exec([binary, *command, *flags], timeout_s=timeout_s)


async def send_chat_message(binary: str, chat_id: str, text: str, *, timeout_s: float) -> str:
    """Send one message into one Orca chat: the context plane's only write.

    Orca queues it behind a running turn, as a typed message would, and
    refuses terminal agents. ``--now`` (steering a running turn) is never passed.

    Args:
        binary: The Orca CLI executable.
        chat_id: The chat's ``orca_session_id:<uuid>``.
        text: The message, exactly as it should arrive.
        timeout_s: Seconds before the process is killed.

    Returns:
        Orca's JSON answer, which says whether the chat took the message,
        even when Orca exits non-zero to refuse it.

    Raises:
        CommandRefusedError: If the id is not a chat id or the message is empty.
        SourceUnavailableError: If Orca cannot be reached, fails, or does not
            answer in time (the message may then have been taken).
    """
    if not _CHAT_ID.match(chat_id):
        raise CommandRefusedError(f"{chat_id!r} is not an Orca chat id")
    message = text.strip()
    # Orca's parser reads a value starting with "--" as a flag, so the dashes go.
    if message.startswith("--"):
        message = message.lstrip("-").lstrip()
    if not message:
        raise CommandRefusedError("an empty message is not sent")
    argv = [binary, "agent", "send", "--id", chat_id, "--text", message, "--json"]
    # A refused send exits 1 with its reason in the JSON on standard output.
    return await _exec(argv, timeout_s=timeout_s, answer_on_failure=True)


async def run_git(
    binary: str, repo: Path, subcommand: str, args: Sequence[str] = (), *, timeout_s: float
) -> str:
    """Run a read-only git command in one repository.

    Args:
        binary: The git executable.
        repo: The repository to read.
        subcommand: ``log`` or ``status``.
        args: Arguments, each checked against the allowed shapes.
        timeout_s: Seconds before the process is killed.

    Returns:
        The command's standard output.

    Raises:
        CommandRefusedError: If the subcommand or an argument is not allowed.
        SourceUnavailableError: If git cannot be run or fails.
    """
    if subcommand not in _GIT_SUBCOMMANDS:
        raise CommandRefusedError(f"git {subcommand} is not a read-only command")
    for arg in args:
        if not any(shape.match(arg) for shape in _GIT_ARGS):
            raise CommandRefusedError(f"git argument {arg!r} is not allowed")
    # Without this, `git status` may rewrite the index: a write from a read-only tool.
    argv = [binary, "--no-optional-locks", "-C", str(repo), subcommand, *args]
    return await _exec(argv, timeout_s=timeout_s, env={"GIT_OPTIONAL_LOCKS": "0"})
