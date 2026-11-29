"""Claude Mem: what was decided and what happened, as summaries (plan 003, G2, tier 0).

Read straight from the SQLite store, read-only. Spike S3 found that neither of
Claude Mem's own search paths ranks usefully for a spoken question: one
returns the newest loose match, the other returns the question that started a
session. So the ranking here is Kairos's own: nearest matches first, recent
ones preferred among those, decisions and summaries ahead of everything else,
and raw prompts left out.
"""

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from kairos.context.errors import SourceUnavailableError
from kairos.context.settings import ContextSettings
from kairos.context.text import words

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0
_SECONDS_PER_DAY = 86400.0
_MIN_TERM_CHARS = 3
_MAX_TERMS = 12
# Words too common in spoken questions to help a full-text match.
_STOPWORDS = frozenset(
    (
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "did",
        "does",
        "was",
        "were",
        "are",
        "about",
        "again",
        "have",
        "has",
        "had",
        "you",
        "your",
        "our",
        "remind",
        "tell",
        "know",
        "think",
        "decide",
        "decided",
        "thing",
        "land",
        "going",
        "from",
        "into",
        "get",
        "got",
        "just",
        "like",
        "can",
        "could",
        "would",
        "should",
        "will",
        "its",
    )
)
# A decision is what "what did we decide" wants; a summary is the next best record.
_KIND_WEIGHT = {"decision": 1.0, "summary": 0.9}
_OTHER_KIND_WEIGHT = 0.7
# Among records near enough to count, how much nearness, kind and recency each decide.
_RANK_RELEVANCE = 0.5
_RANK_KIND = 0.25
_RANK_RECENCY = 0.25

_SUMMARY_SQL = """
SELECT 'summary', s.project, s.request, s.learned, s.completed, s.created_at_epoch,
       bm25(session_summaries_fts)
FROM session_summaries_fts
JOIN session_summaries s ON s.id = session_summaries_fts.rowid
WHERE session_summaries_fts MATCH ? AND s.created_at_epoch BETWEEN ? AND ?
ORDER BY bm25(session_summaries_fts) LIMIT ?
"""

_OBSERVATION_SQL = """
SELECT o.type, o.project, o.title, o.narrative, o.subtitle, o.created_at_epoch,
       bm25(observations_fts)
FROM observations_fts
JOIN observations o ON o.id = observations_fts.rowid
WHERE observations_fts MATCH ? AND o.created_at_epoch BETWEEN ? AND ?
ORDER BY bm25(observations_fts) LIMIT ?
"""


@dataclass(frozen=True)
class MemoryHit:
    """One memory record that matched a question."""

    kind: str
    label: str
    title: str
    body: str
    when: datetime
    relevance: float


def match_query(question: str) -> str | None:
    """Turn a spoken question into a full-text query.

    Args:
        question: What was asked, in the person's words.

    Returns:
        Quoted terms joined with OR, or ``None`` when no term is worth
        searching for.

    Raises:
        TypeError: If ``question`` is not a string.
    """
    terms = list(
        dict.fromkeys(
            word
            for word in words(question)
            if len(word) >= _MIN_TERM_CHARS and word not in _STOPWORDS and "'" not in word
        )
    )[:_MAX_TERMS]
    return " OR ".join(f'"{term}"' for term in terms) if terms else None


class ClaudeMemSource:
    """Searches Claude Mem's summaries and observations, read-only."""

    def __init__(self, settings: ContextSettings) -> None:
        """Create the source.

        Args:
            settings: Supplies the database path and the ranking knobs.

        Raises:
            TypeError: If ``settings`` is not a :class:`ContextSettings`.
        """
        self._settings = settings

    def _rows(self, match: str, since_ms: int, until_ms: int) -> list[tuple]:
        """Run both full-text queries. Blocking: called off the event loop.

        Args:
            match: The full-text query.
            since_ms: Start of the window, epoch milliseconds.
            until_ms: End of the window, epoch milliseconds.

        Returns:
            Matching rows from summaries and observations.

        Raises:
            SourceUnavailableError: If the store is missing or cannot be read.
        """
        path = self._settings.claude_mem_db.expanduser()
        if not path.exists():
            raise SourceUnavailableError("Claude Mem's store is not on this machine")
        params = (match, since_ms, until_ms, self._settings.memory_candidates)
        try:
            # mode=ro: the store belongs to Claude Mem and is never written from here.
            connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=1.0)
            try:
                return [
                    row
                    for sql in (_SUMMARY_SQL, _OBSERVATION_SQL)
                    for row in connection.execute(sql, params).fetchall()
                ]
            finally:
                connection.close()
        except sqlite3.Error as exc:
            logger.exception("Claude Mem search failed")
            raise SourceUnavailableError("Claude Mem's store could not be searched") from exc

    def _ranked(self, rows: list[tuple], now: datetime) -> list[MemoryHit]:
        """Order matches: the nearest first, then kind and recency among those.

        Args:
            rows: Raw matches, each ending in its bm25 score (lower is nearer).
            now: The present, for the recency bonus.

        Returns:
            Hits within the relevance floor, best first.

        Raises:
            ZeroDivisionError: Never; scores of zero are excluded.
        """
        best_by_kind: dict[bool, float] = {}
        for row in rows:
            is_summary = row[0] == "summary"
            best_by_kind[is_summary] = min(best_by_kind.get(is_summary, 0.0), row[6])
        half_life = self._settings.memory_recency_half_life_days
        scored: list[tuple[float, MemoryHit]] = []
        for kind, label, title, body, extra, epoch_ms, score in rows:
            # Each table has its own bm25 scale, so relevance is relative to its best row.
            best = best_by_kind[kind == "summary"]
            relevance = score / best if best < 0 else 0.0
            if relevance < self._settings.memory_relevance_floor:
                continue
            when = datetime.fromtimestamp(epoch_ms / _MS_PER_S, tz=UTC)
            age_days = max((now - when).total_seconds(), 0.0) / _SECONDS_PER_DAY
            weight = _KIND_WEIGHT.get(kind, _OTHER_KIND_WEIGHT)
            rank = (
                _RANK_RELEVANCE * relevance
                + _RANK_KIND * weight
                + _RANK_RECENCY * 0.5 ** (age_days / half_life)
            )
            hit = MemoryHit(
                kind=kind,
                label=label or "",
                title=(title or "").strip(),
                body=" ".join(part.strip() for part in (body, extra) if part and part.strip()),
                when=when,
                relevance=relevance,
            )
            scored.append((rank, hit))
        return [hit for _, hit in sorted(scored, key=lambda item: item[0], reverse=True)]

    async def search(
        self, question: str, *, since: datetime | None, until: datetime | None
    ) -> list[MemoryHit]:
        """Find the memory records nearest to a question.

        Args:
            question: What was asked.
            since: Start of the window, or ``None`` for all time.
            until: End of the window, or ``None`` for now.

        Returns:
            Ranked hits across every project; the caller filters by project.

        Raises:
            SourceUnavailableError: If the store is missing or cannot be read.
        """
        match = match_query(question)
        if match is None:
            return []
        now = datetime.now(UTC)
        since_ms = int(since.timestamp() * _MS_PER_S) if since else 0
        until_ms = int((until or now).timestamp() * _MS_PER_S)
        rows = await asyncio.to_thread(self._rows, match, since_ms, until_ms)
        return self._ranked(rows, now)
