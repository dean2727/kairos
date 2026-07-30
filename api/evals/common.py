"""Shared helpers for the memory-layer evals.

Every eval runs the real prompt file through the real digest client
(temperature 0, fixed seed — the deterministic settings the digest itself
uses), against a small human-labeled JSONL dataset, scored by deterministic
matchers rather than another LLM.
"""

import json
from pathlib import Path

_DATASETS = Path(__file__).parent / "datasets"


class DatasetError(Exception):
    """Raised when an eval dataset is missing or malformed."""


def load_dataset(name: str) -> list[dict]:
    """Load one human-labeled JSONL dataset.

    Args:
        name: Dataset file stem (e.g. ``"fact_extraction"``).

    Returns:
        One dict per labeled example, each with ``input`` and ``expected``.

    Raises:
        DatasetError: If the file is missing or a line is not valid JSON
            (wraps ``OSError`` / ``json.JSONDecodeError``).
    """
    path = _DATASETS / f"{name}.jsonl"
    try:
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"dataset {name} unreadable: {exc}") from exc


def contains_all(haystack: str, keywords: list[str]) -> bool:
    """Case-insensitive check that every keyword appears in a text.

    Args:
        haystack: Text to search.
        keywords: Words/phrases that must all be present.

    Returns:
        True when every keyword is found.

    Raises:
        TypeError: If inputs are not strings.
    """
    lowered = haystack.lower()
    return all(keyword.lower() in lowered for keyword in keywords)
