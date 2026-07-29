"""Sensei corpus loader — constitution, per-arm playbooks, and judge rubrics.

The corpus lives at ``api/sensei/`` as human-versioned markdown. This module
loads it at boot, validates every arm in :data:`kairos.models.ARMS` has both a
playbook and a rubric, and stamps the whole corpus with a stable content hash
that lands in ``Trace.corpus_hash``.
"""

import hashlib
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from kairos.models import ARMS

logger = logging.getLogger(__name__)

# Repo layout is fixed: this package is api/kairos/sensei, corpus is api/sensei.
_CORPUS_DIR = Path(__file__).resolve().parents[2] / "sensei"

_CONSTITUTION_FILE = "constitution.md"
_PLAYBOOKS_DIR = "playbooks"
_RUBRICS_DIR = "rubrics"


class SenseiError(Exception):
    """Base error for the sensei corpus module."""


class CorpusMissingError(SenseiError):
    """Raised when a required corpus file (constitution, playbook, rubric) is absent."""


class SenseiCorpus(BaseModel):
    """The full sensei corpus, loaded and hashed.

    Attributes:
        constitution: Hard constraints, human-edited only.
        playbooks: Arm name -> playbook markdown (how to perform the move).
        rubrics: Arm name -> rubric markdown (how the night judge grades it).
        content_hash: Stable sha256 over sorted file paths + contents; written
            to ``Trace.corpus_hash`` so every decision is traceable to the
            exact corpus version that produced it.
    """

    model_config = ConfigDict(frozen=True)

    constitution: str
    playbooks: dict[str, str]
    rubrics: dict[str, str]
    content_hash: str


def _read_corpus_file(path: Path, description: str) -> str:
    """Read one corpus markdown file.

    Args:
        path: Absolute path to the file.
        description: Human-readable name for error messages
            (e.g. "playbook for arm 'clarify'").

    Returns:
        The file's text content.

    Raises:
        CorpusMissingError: If the file does not exist or cannot be read
            (wraps ``FileNotFoundError``/``OSError``).
    """
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.exception("failed to read %s at %s", description, path)
        raise CorpusMissingError(f"missing or unreadable {description}: {path}") from exc


def _compute_content_hash(files: dict[str, str]) -> str:
    """Compute a deterministic sha256 over the corpus files.

    Paths are sorted and each (path, content) pair is length-prefixed so the
    hash is stable across load order and unambiguous across file boundaries.

    Args:
        files: Corpus-relative posix path -> file content.

    Returns:
        Hex-encoded sha256 digest.

    Raises:
        UnicodeEncodeError: If a path or content cannot be UTF-8 encoded
            (effectively never for files read as UTF-8).
    """
    digest = hashlib.sha256()
    for rel_path in sorted(files):
        for part in (rel_path.encode(), files[rel_path].encode()):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


def load_corpus(corpus_dir: Path | None = None) -> SenseiCorpus:
    """Load and validate the sensei corpus from disk.

    Args:
        corpus_dir: Corpus root directory; defaults to ``api/sensei/``
            resolved relative to this package.

    Returns:
        A frozen :class:`SenseiCorpus` with the constitution, one playbook
        and one rubric per arm in :data:`kairos.models.ARMS`, and a
        deterministic content hash.

    Raises:
        CorpusMissingError: If the constitution is missing, or any arm lacks
            a playbook or rubric (subclass of :class:`SenseiError`).
    """
    root = corpus_dir if corpus_dir is not None else _CORPUS_DIR

    files: dict[str, str] = {
        _CONSTITUTION_FILE: _read_corpus_file(root / _CONSTITUTION_FILE, "constitution")
    }
    playbooks: dict[str, str] = {}
    rubrics: dict[str, str] = {}
    for arm in ARMS:
        for subdir, target in ((_PLAYBOOKS_DIR, playbooks), (_RUBRICS_DIR, rubrics)):
            rel_path = f"{subdir}/{arm}.md"
            target[arm] = _read_corpus_file(
                root / subdir / f"{arm}.md", f"{subdir[:-1]} for arm '{arm}'"
            )
            files[rel_path] = target[arm]

    corpus = SenseiCorpus(
        constitution=files[_CONSTITUTION_FILE],
        playbooks=playbooks,
        rubrics=rubrics,
        content_hash=_compute_content_hash(files),
    )
    logger.info("sensei corpus loaded: %d arms, hash %s", len(ARMS), corpus.content_hash[:12])
    return corpus


__all__ = ["CorpusMissingError", "SenseiCorpus", "SenseiError", "load_corpus"]
