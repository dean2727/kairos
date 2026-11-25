"""Find questions Dean asked more than once, for hand-labeling (plan 003 §7.1, spike S6).

Reads the claude-mem prompt tape read-only, keeps the prompts that look like
information-seeking questions ("probes"), embeds them with the same model Kairos
uses, and writes the highest-similarity pairs asked more than a few days apart
to a CSV with an empty ``label`` column.

    cd api && PYTHONPATH=$PWD uv run --with sentence-transformers \
        python scripts/find_reasks.py

Probe heuristic (cheap, deliberately conservative), applied to the first
non-empty line of each prompt:

1. Drop prompts outside the configured length bounds (tiny acks, pasted logs).
2. Drop harness-injected text (``<command-...>``, interruptions) and slash commands.
3. Drop polite instructions ("can you fix ...") and imperatives ("fix the test").
4. Keep what starts with an interrogative ("how", "why", "is", "explain", ...)
   or has a ``?`` early in the prompt.

The store holds many prompts twice (re-ingested months apart, and whole sessions
copied under a new id), so before pairing: rows repeating a text inside one
session are collapsed, sessions that mostly repeat an earlier session are
dropped, and a pair must span two different sessions.

Each prompt appears in at most one output pair, so one question asked ten times
does not fill the whole sheet. Labels (recall_gap, deepening, verification,
context_reestablishment, operational_lookup) are left for Dean.
"""

import csv
import logging
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.decision.readers_types import reader_settings
from kairos.logging_conf import setup_logging

logger = logging.getLogger(__name__)

# Same search order as kairos.config so the script runs from api/ or the repo root.
_ENV_FILES = (".env", "../.env")
_MS_PER_DAY = 86_400_000

_QUERY = """
    SELECT id, content_session_id, prompt_text, created_at_epoch
    FROM user_prompts
    WHERE length(prompt_text) BETWEEN ? AND ?
    ORDER BY created_at_epoch
"""

_INJECTED = re.compile(
    r"^(<|/|\[request interrupted|caveat:|this session is being continued|do exactly this)",
    re.IGNORECASE,
)
_ACTION_VERBS = (
    r"fix|add|implement|write|create|update|refactor|remove|delete|run|commit|push|make|"
    r"change|rename|move|build|deploy|install|set up|setup|read|look|check|review|find|"
    r"search|investigate|debug|plan|revert|merge|test|use|try|continue|proceed|go ahead|do it"
)
_POLITE_COMMAND = re.compile(
    rf"^(can|could|would|will) you (please )?({_ACTION_VERBS})\b", re.IGNORECASE
)
_IMPERATIVE = re.compile(
    rf"^((please|pls) )?({_ACTION_VERBS}|yes|no|ok|okay|lgtm|let's|lets)\b", re.IGNORECASE
)
_INTERROGATIVE = re.compile(
    r"^(what|what's|whats|why|how|how's|when|where|which|who|whose|is|are|was|were|does|do|"
    r"did|can|could|should|would|will|has|have|isn't|aren't|doesn't|don't|explain|"
    r"remind me|tell me|any idea|wait,? (what|why|how))\b",
    re.IGNORECASE,
)

_CSV_FIELDS = (
    "similarity",
    "gap_days",
    "date_a",
    "prompt_a",
    "date_b",
    "prompt_b",
    "id_a",
    "id_b",
    "label",
)


class ReaskError(Exception):
    """Base error for the re-ask finder."""


class PromptStoreError(ReaskError):
    """Raised when the claude-mem database cannot be opened or read."""


class EmbeddingUnavailableError(ReaskError):
    """Raised when the real embedding model cannot be loaded."""


class ReaskOutputError(ReaskError):
    """Raised when the output CSV cannot be written."""


class ReaskSettings(BaseSettings):
    """Tunables for the re-ask finder.

    Attributes:
        db_path: claude-mem SQLite database, opened read-only.
        output_path: Destination CSV (gitignored; it holds verbatim prompts).
        similarity_threshold: Cosine similarity at/above which two probes are
            candidate re-asks.
        min_gap_days: Pairs must be asked strictly more than this many days apart.
        top_n: Number of highest-similarity pairs written.
        min_chars: Prompts shorter than this are skipped (acks, "yes").
        max_chars: Prompts longer than this are skipped (pasted logs dominate
            the embedding).
        question_mark_window: A ``?`` within this many leading characters marks
            a question even without an interrogative opener.
        session_copy_overlap: Share of a session's distinct prompts that must
            already appear in one earlier session for it to count as a copy.
        session_copy_min_prompts: Sessions with fewer distinct prompts than
            this are never treated as copies (one shared line is not a copy).
        embed_batch_size: Texts per encode batch.
        block_rows: Rows per similarity block, bounding memory at
            ``block_rows * n_probes`` floats.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    db_path: Path = Field(Path("~/.claude-mem/claude-mem.db"), validation_alias="REASK_DB_PATH")
    output_path: Path = Field(Path("data/reask_pairs.csv"), validation_alias="REASK_OUTPUT_PATH")
    # bge-small puts unrelated short texts around 0.6-0.7; 0.85 is "same question".
    similarity_threshold: float = Field(0.85, validation_alias="REASK_SIMILARITY_THRESHOLD")
    min_gap_days: float = Field(3.0, validation_alias="REASK_MIN_GAP_DAYS")
    top_n: int = Field(50, validation_alias="REASK_TOP_N")
    min_chars: int = Field(15, validation_alias="REASK_MIN_CHARS")
    max_chars: int = Field(800, validation_alias="REASK_MAX_CHARS")
    question_mark_window: int = Field(300, validation_alias="REASK_QUESTION_MARK_WINDOW")
    session_copy_overlap: float = Field(0.8, validation_alias="REASK_SESSION_COPY_OVERLAP")
    session_copy_min_prompts: int = Field(3, validation_alias="REASK_SESSION_COPY_MIN_PROMPTS")
    embed_batch_size: int = Field(64, validation_alias="REASK_EMBED_BATCH_SIZE")
    block_rows: int = Field(1024, validation_alias="REASK_BLOCK_ROWS")


@lru_cache
def reask_settings() -> ReaskSettings:
    """Load and cache re-ask settings.

    Returns:
        Validated settings (all fields have defaults).

    Raises:
        ReaskError: If a provided override fails type validation.
    """
    try:
        return ReaskSettings()
    except Exception as exc:
        logger.exception("re-ask settings failed validation")
        raise ReaskError(f"re-ask settings invalid: {exc}") from exc


@dataclass(frozen=True)
class Prompt:
    """One row from ``user_prompts``."""

    id: int
    session_id: str
    text: str
    epoch_ms: int


@dataclass(frozen=True)
class Pair:
    """Two probes, earlier first, with their cosine similarity."""

    earlier: Prompt
    later: Prompt
    similarity: float


def load_prompts(db_path: Path, min_chars: int, max_chars: int) -> list[Prompt]:
    """Read prompts within the length bounds from claude-mem, read-only.

    Args:
        db_path: Path to ``claude-mem.db`` (``~`` is expanded).
        min_chars: Minimum prompt length kept.
        max_chars: Maximum prompt length kept.

    Returns:
        Prompts ordered oldest first.

    Raises:
        PromptStoreError: If the file is missing or the query fails
            (wraps ``sqlite3.OperationalError`` / ``sqlite3.DatabaseError``).
    """
    path = db_path.expanduser().resolve()
    if not path.is_file():
        raise PromptStoreError(f"claude-mem database not found at {path}")
    # mode=ro makes SQLite refuse every write, including journal/WAL checkpoints.
    uri = f"{path.as_uri()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            rows = conn.execute(_QUERY, (min_chars, max_chars)).fetchall()
    except sqlite3.Error as exc:
        logger.exception("reading user_prompts failed")
        raise PromptStoreError(f"cannot read user_prompts from {path}: {exc}") from exc
    return [Prompt(id=r[0], session_id=r[1], text=r[2], epoch_ms=r[3]) for r in rows]


def _normalize(text: str) -> str:
    """Fold case and whitespace so re-ingested copies of a prompt compare equal.

    Args:
        text: Raw prompt text.

    Returns:
        Lower-cased text with runs of whitespace collapsed.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    return " ".join(text.lower().split())


def drop_duplicates(
    prompts: list[Prompt], copy_overlap: float, copy_min_prompts: int
) -> list[Prompt]:
    """Remove store duplicates so only genuinely separate asks remain.

    Args:
        prompts: Prompts ordered oldest first.
        copy_overlap: Share of a session's distinct prompts found in one earlier
            session at/above which the later session is dropped as a copy.
        copy_min_prompts: Minimum distinct prompts before a session can be a copy.

    Returns:
        Prompts ordered oldest first: the earliest row per text within each
        session, minus sessions that are copies of an earlier one.

    Raises:
        TypeError: If a prompt's text is not a string.
    """
    seen: set[tuple[str, str]] = set()
    unique: list[Prompt] = []
    by_session: dict[str, set[str]] = defaultdict(set)
    for prompt in prompts:
        key = (prompt.session_id, _normalize(prompt.text))
        if key in seen:
            continue
        seen.add(key)
        unique.append(prompt)
        by_session[prompt.session_id].add(key[1])

    # Sessions in order of first appearance; a copy is judged only against earlier ones.
    sessions_with_text: dict[str, list[str]] = defaultdict(list)
    copies: set[str] = set()
    for session_id, texts in by_session.items():
        overlap = Counter(
            earlier
            for text in texts
            for earlier in sessions_with_text[text]
            if earlier not in copies
        )
        best = max(overlap.values(), default=0)
        if len(texts) >= copy_min_prompts and best / len(texts) >= copy_overlap:
            copies.add(session_id)
            continue
        for text in texts:
            sessions_with_text[text].append(session_id)
    return [p for p in unique if p.session_id not in copies]


def _first_line(text: str) -> str:
    """Return the first non-empty line of a prompt, stripped.

    Args:
        text: Raw prompt text.

    Returns:
        The first line with content, or ``""`` for blank text.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def is_probe(text: str, question_mark_window: int) -> bool:
    """Decide whether a prompt is an information-seeking question.

    Args:
        text: Raw prompt text.
        question_mark_window: Leading characters searched for a ``?``.

    Returns:
        ``True`` when the prompt passes the heuristic in the module docstring.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    head = _first_line(text)
    if not head or _INJECTED.match(head):
        return False
    if _POLITE_COMMAND.match(head) or _IMPERATIVE.match(head):
        return False
    return bool(_INTERROGATIVE.match(head)) or "?" in text.strip()[:question_mark_window]


def embed(texts: list[str], batch_size: int) -> np.ndarray:
    """Embed texts with Kairos's configured model, unit-normalized.

    Loads the model directly rather than via ``readers_local`` because that
    module silently falls back to a hash stub, which would make every pair noise.

    Args:
        texts: Texts to embed.
        batch_size: Texts per encode batch.

    Returns:
        ``float32`` array of shape ``(len(texts), dim)``, rows unit-normalized.

    Raises:
        EmbeddingUnavailableError: If sentence-transformers is not installed or
            the weights cannot be loaded (wraps ``ImportError`` / ``OSError``).
    """
    model_name = reader_settings().embedding_model
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
    except (ImportError, OSError) as exc:
        logger.exception("embedding model %s unavailable", model_name)
        raise EmbeddingUnavailableError(
            f"cannot load {model_name}; run with `uv run --with sentence-transformers`"
        ) from exc
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    )
    return np.asarray(vectors, dtype=np.float32)


def candidate_pairs(
    probes: list[Prompt],
    embeddings: np.ndarray,
    threshold: float,
    min_gap_days: float,
    block_rows: int,
) -> list[tuple[float, int, int]]:
    """Find probe pairs from different sessions, above the threshold and time gap.

    Args:
        probes: Probes ordered oldest first, aligned with ``embeddings``.
        embeddings: Unit-normalized embeddings, one row per probe.
        threshold: Minimum cosine similarity.
        min_gap_days: Pairs must be strictly more than this many days apart.
        block_rows: Rows per similarity block.

    Returns:
        ``(similarity, i, j)`` tuples with ``i < j``, highest similarity first.

    Raises:
        ValueError: If ``embeddings`` and ``probes`` lengths disagree.
    """
    if embeddings.shape[0] != len(probes):
        raise ValueError(f"{embeddings.shape[0]} embeddings for {len(probes)} probes")
    epochs = np.fromiter((p.epoch_ms for p in probes), dtype=np.int64, count=len(probes))
    min_gap_ms = min_gap_days * _MS_PER_DAY
    codes = {sid: n for n, sid in enumerate(dict.fromkeys(p.session_id for p in probes))}
    sessions = np.fromiter((codes[p.session_id] for p in probes), dtype=np.int64, count=len(probes))
    found: list[tuple[float, int, int]] = []
    for start in range(0, len(probes), block_rows):
        stop = min(start + block_rows, len(probes))
        sims = embeddings[start:stop] @ embeddings.T
        gaps = np.abs(epochs[start:stop, None] - epochs[None, :])
        # Upper triangle only, so each unordered pair is seen once.
        upper = np.arange(start, stop)[:, None] < np.arange(len(probes))[None, :]
        # Same-session repeats are re-ingestion or rephrasing, not a question asked again.
        other_session = sessions[start:stop, None] != sessions[None, :]
        rows, cols = np.nonzero((sims >= threshold) & (gaps > min_gap_ms) & upper & other_session)
        found.extend(
            (float(sims[r, c]), start + int(r), int(c)) for r, c in zip(rows, cols, strict=True)
        )
    found.sort(key=lambda t: t[0], reverse=True)
    return found


def select_pairs(
    probes: list[Prompt], candidates: list[tuple[float, int, int]], top_n: int
) -> list[Pair]:
    """Greedily keep the best pairs, each prompt used at most once.

    Args:
        probes: Probes ordered oldest first.
        candidates: ``(similarity, i, j)`` tuples, highest first, ``i < j``.
        top_n: Maximum pairs returned.

    Returns:
        Up to ``top_n`` pairs, highest similarity first.

    Raises:
        IndexError: If a candidate index is outside ``probes``.
    """
    used: set[int] = set()
    pairs: list[Pair] = []
    for similarity, i, j in candidates:
        if len(pairs) >= top_n:
            break
        if i in used or j in used:
            continue
        used.update((i, j))
        pairs.append(Pair(earlier=probes[i], later=probes[j], similarity=similarity))
    return pairs


def _fmt_date(epoch_ms: int) -> str:
    """Format a millisecond epoch as local ``YYYY-MM-DD HH:MM``.

    Args:
        epoch_ms: Milliseconds since the Unix epoch.

    Returns:
        The local-time string.

    Raises:
        OverflowError: If the timestamp is out of range for the platform.
    """
    return datetime.fromtimestamp(epoch_ms / 1000).astimezone().strftime("%Y-%m-%d %H:%M")


def write_csv(pairs: list[Pair], output_path: Path) -> Path:
    """Write pairs to CSV with an empty ``label`` column.

    Args:
        pairs: Pairs to write, in output order.
        output_path: Destination; parent directories are created.

    Returns:
        The resolved path written.

    Raises:
        ReaskOutputError: If the file cannot be written (wraps ``OSError``).
    """
    path = output_path.expanduser().resolve()
    rows = (
        {
            "similarity": f"{pair.similarity:.4f}",
            "gap_days": f"{(pair.later.epoch_ms - pair.earlier.epoch_ms) / _MS_PER_DAY:.1f}",
            "date_a": _fmt_date(pair.earlier.epoch_ms),
            "prompt_a": pair.earlier.text,
            "date_b": _fmt_date(pair.later.epoch_ms),
            "prompt_b": pair.later.text,
            "id_a": pair.earlier.id,
            "id_b": pair.later.id,
            "label": "",
        }
        for pair in pairs
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        logger.exception("writing %s failed", path)
        raise ReaskOutputError(f"cannot write {path}: {exc}") from exc
    return path


def main() -> int:
    """Run the pipeline end to end.

    Returns:
        Process exit code: 0 on success, 1 on a handled failure.

    Raises:
        ReaskError: Never; handled failures are logged and mapped to exit code 1.
    """
    setup_logging()
    try:
        settings = reask_settings()
        prompts = load_prompts(settings.db_path, settings.min_chars, settings.max_chars)
        distinct = drop_duplicates(
            prompts, settings.session_copy_overlap, settings.session_copy_min_prompts
        )
        probes = [p for p in distinct if is_probe(p.text, settings.question_mark_window)]
        logger.info(
            "prompts=%d after_dedupe=%d probes=%d", len(prompts), len(distinct), len(probes)
        )
        if len(probes) < 2:
            logger.warning("fewer than two probes; nothing to pair")
            return 0
        embeddings = embed([p.text for p in probes], settings.embed_batch_size)
        candidates = candidate_pairs(
            probes,
            embeddings,
            settings.similarity_threshold,
            settings.min_gap_days,
            settings.block_rows,
        )
        pairs = select_pairs(probes, candidates, settings.top_n)
        path = write_csv(pairs, settings.output_path)
    except ReaskError:
        logger.exception("re-ask search failed")
        return 1
    logger.info(
        "candidates=%d written=%d threshold=%.2f gap>%.1fd -> %s",
        len(candidates),
        len(pairs),
        settings.similarity_threshold,
        settings.min_gap_days,
        path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
