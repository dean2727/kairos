"""Operationally tunable knobs for the context plane (plan 003, G2 and G3)."""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


class ContextSettings(BaseSettings):
    """Configuration for the read-only sources and the project resolver.

    Attributes:
        context_sources: Master switch. Off, no source is read and the voice
            pipeline is untouched. Only meaningful where the sources exist,
            which today is the Mac.
        orca_bin: Orca CLI executable.
        git_bin: git executable.
        claude_mem_db: Claude Mem's SQLite store; opened read-only.
        claude_transcripts_dirs: Where Claude Code keeps session transcripts:
            folders or glob patterns, one per Claude profile.
        codex_sessions_dir: Where Codex keeps session transcripts.
        registry_path: The project registry file. It names real people, so it
            lives outside the repository.
        command_timeout_s: Longest one read-only command may run.
        result_max_chars: Cap on one tool result, so a lookup cannot swamp the
            voice model's prompt.
        terminal_max_read: Most terminals read in one status lookup.
        terminal_tail_lines: Trailing screen lines kept per terminal.
        recent_window_hours: Window used when a question about recent work
            names no time.
        recent_commits_per_project: Commits listed per project.
        recent_sessions_per_project: Agent sessions listed per project.
        transcript_scan_limit: Most transcript files inspected per lookup.
        transcript_reply_chars: Characters of a session's last reply kept
            in a recent-work result.
        transcript_search_days: How far back a chat search looks when the
            question names no time.
        transcript_search_files: Most transcript files a chat search reads.
        transcript_search_bytes: Bytes read from the end of each file in a
            chat search.
        transcript_search_results: Passages a chat search returns.
        transcript_passage_chars: Characters kept per passage.
        transcript_relevance_floor: Share of the best match's score a chat
            message needs before recency picks among them.
        transcript_read_chars: Most characters of one message a whole-message
            read returns; a longer one loses its middle.
        transcript_recency_half_life_days: Age at which a passage's recency
            bonus has halved.
        memory_max_results: Records returned by a memory search.
        memory_candidates: Full-text matches fetched per table before ranking.
        memory_relevance_floor: Share of the best match's relevance a record
            needs to stay in the running.
        memory_recency_half_life_days: Age at which a record's recency bonus
            has halved.
        resolver_min_score: Score a project needs before it is a candidate.
        resolver_ask_margin: Lead the top project needs over the next before
            Kairos acts on it alone. A constant until outcomes can move it.
        resolver_weight_named: Weight when the project is named.
        resolver_weight_person: Weight when one of its people is named.
        resolver_weight_keyword: Weight when one of its keywords is said.
        resolver_weight_carry: Weight for the project the conversation was
            already about.
        resolver_weight_active: Weight for a project whose terminals are busy.
        focus_ttl_s: How long a focus snapshot is reused before a refresh.
        focus_active_minutes: Terminal output newer than this counts as activity.
        context_reader_tier: Run the context-conditioned interpretation tier.
            Off saves one reader call per turn.
        chat_send: Offer the one tool that writes: continuing an Orca chat
            with a message Dean has heard and agreed to.
        chat_read_entries: Newest entries of a chat read to find its agent's
            latest message; tool calls count as entries.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    context_sources: bool = Field(False, validation_alias="CONTEXT_SOURCES")
    orca_bin: str = Field("orca", validation_alias="CONTEXT_ORCA_BIN")
    git_bin: str = Field("git", validation_alias="CONTEXT_GIT_BIN")
    claude_mem_db: Path = Field(
        Path("~/.claude-mem/claude-mem.db"), validation_alias="CONTEXT_CLAUDE_MEM_DB"
    )
    # A second Claude profile keeps its chats in its own folder, e.g. ~/.claude-work/projects.
    claude_transcripts_dirs: list[str] = Field(
        ["~/.claude/projects", "~/.claude-*/projects"],
        validation_alias="CONTEXT_CLAUDE_TRANSCRIPTS_DIRS",
    )
    codex_sessions_dir: Path = Field(
        Path("~/.codex/sessions"), validation_alias="CONTEXT_CODEX_SESSIONS_DIR"
    )
    registry_path: Path = Field(
        Path("~/.kairos/registry.toml"), validation_alias="CONTEXT_REGISTRY_PATH"
    )
    # An Orca screen read measured 0.10 to 0.26 s (plan 003 S2); 4 s is a hung command.
    command_timeout_s: float = Field(4.0, validation_alias="CONTEXT_COMMAND_TIMEOUT_S")
    result_max_chars: int = Field(4000, validation_alias="CONTEXT_RESULT_MAX_CHARS")
    terminal_max_read: int = Field(6, validation_alias="CONTEXT_TERMINAL_MAX_READ")
    terminal_tail_lines: int = Field(8, validation_alias="CONTEXT_TERMINAL_TAIL_LINES")
    recent_window_hours: int = Field(24, validation_alias="CONTEXT_RECENT_WINDOW_HOURS")
    recent_commits_per_project: int = Field(6, validation_alias="CONTEXT_RECENT_COMMITS")
    recent_sessions_per_project: int = Field(3, validation_alias="CONTEXT_RECENT_SESSIONS")
    transcript_scan_limit: int = Field(40, validation_alias="CONTEXT_TRANSCRIPT_SCAN_LIMIT")
    transcript_reply_chars: int = Field(600, validation_alias="CONTEXT_TRANSCRIPT_REPLY_CHARS")
    transcript_search_days: int = Field(14, validation_alias="CONTEXT_TRANSCRIPT_SEARCH_DAYS")
    transcript_search_files: int = Field(20, validation_alias="CONTEXT_TRANSCRIPT_SEARCH_FILES")
    # A busy chat writes megabytes of tool output an hour; 16 MiB still reaches the morning.
    # Measured: 140 ms for one project, 250 ms for all, tool-output lines skipped unread.
    transcript_search_bytes: int = Field(
        16 * 1024 * 1024, validation_alias="CONTEXT_TRANSCRIPT_SEARCH_BYTES"
    )
    transcript_search_results: int = Field(4, validation_alias="CONTEXT_TRANSCRIPT_SEARCH_RESULTS")
    transcript_passage_chars: int = Field(600, validation_alias="CONTEXT_TRANSCRIPT_PASSAGE_CHARS")
    transcript_read_chars: int = Field(6000, validation_alias="CONTEXT_TRANSCRIPT_READ_CHARS")
    transcript_relevance_floor: float = Field(
        0.6, validation_alias="CONTEXT_TRANSCRIPT_RELEVANCE_FLOOR"
    )
    transcript_recency_half_life_days: float = Field(
        3.0, validation_alias="CONTEXT_TRANSCRIPT_RECENCY_HALF_LIFE_DAYS"
    )
    memory_max_results: int = Field(4, validation_alias="CONTEXT_MEMORY_MAX_RESULTS")
    memory_candidates: int = Field(30, validation_alias="CONTEXT_MEMORY_CANDIDATES")
    # S3: nearest matches first, then prefer recent ones among those.
    memory_relevance_floor: float = Field(0.6, validation_alias="CONTEXT_MEMORY_RELEVANCE_FLOOR")
    memory_recency_half_life_days: float = Field(
        30.0, validation_alias="CONTEXT_MEMORY_RECENCY_HALF_LIFE_DAYS"
    )
    resolver_min_score: float = Field(0.2, validation_alias="CONTEXT_RESOLVER_MIN_SCORE")
    resolver_ask_margin: float = Field(0.25, validation_alias="CONTEXT_RESOLVER_ASK_MARGIN")
    resolver_weight_named: float = Field(1.0, validation_alias="CONTEXT_RESOLVER_WEIGHT_NAMED")
    resolver_weight_person: float = Field(0.9, validation_alias="CONTEXT_RESOLVER_WEIGHT_PERSON")
    resolver_weight_keyword: float = Field(0.6, validation_alias="CONTEXT_RESOLVER_WEIGHT_KEYWORD")
    resolver_weight_carry: float = Field(0.4, validation_alias="CONTEXT_RESOLVER_WEIGHT_CARRY")
    resolver_weight_active: float = Field(0.3, validation_alias="CONTEXT_RESOLVER_WEIGHT_ACTIVE")
    focus_ttl_s: float = Field(15.0, validation_alias="CONTEXT_FOCUS_TTL_S")
    focus_active_minutes: int = Field(30, validation_alias="CONTEXT_FOCUS_ACTIVE_MINUTES")
    context_reader_tier: bool = Field(True, validation_alias="CONTEXT_READER_TIER")
    chat_send: bool = Field(False, validation_alias="CONTEXT_CHAT_SEND")
    chat_read_entries: int = Field(20, ge=1, le=100, validation_alias="CONTEXT_CHAT_READ_ENTRIES")


@lru_cache
def context_settings() -> ContextSettings:
    """Load and cache the context-plane settings.

    Returns:
        Validated settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return ContextSettings()
    except Exception as exc:
        logger.exception("context settings failed validation")
        raise ConfigError(f"context settings invalid: {exc}") from exc
