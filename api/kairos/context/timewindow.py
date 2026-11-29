"""Turn a spoken time ("yesterday", "this morning", "since Monday") into a window.

Spike S3 found that neither Claude Mem search path understands a time phrase:
both treat "last week" as search text. So the phrase is parsed here and handed
to every source as a date range.
"""

import logging
import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta

logger = logging.getLogger(__name__)

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "couple": 2, "few": 3,
}  # fmt: skip
_NOON = time(12)
_EVENING = time(17)
_PARTS = {
    "morning": (time(0), _NOON),
    "afternoon": (_NOON, _EVENING),
    "evening": (_EVENING, time(23, 59, 59)),
    "night": (_EVENING, time(23, 59, 59)),
}
_COUNT = r"(\d+|a|an|one|two|three|four|five|six|seven|couple(?: of)?|few)"
_PAST_SPAN = re.compile(rf"\b(?:last|past|previous)\s+{_COUNT}?\s*(hour|day|week)s?\b")
_AGO = re.compile(rf"\b{_COUNT}\s+(hour|day|week)s?\s+ago\b")
_DAY = re.compile(rf"\b(?:(since|last|on)\s+)?({'|'.join(_WEEKDAYS)})\b")
_PART = re.compile(r"\b(this|yesterday)\s+(morning|afternoon|evening)\b")
_UNIT = {"hour": timedelta(hours=1), "day": timedelta(days=1), "week": timedelta(weeks=1)}


@dataclass(frozen=True)
class TimeWindow:
    """A span of time and the words that named it."""

    since: datetime
    until: datetime
    label: str


def _count(word: str | None) -> int:
    """Read a spoken count.

    Args:
        word: A digit string, a number word, or ``None`` for an implied one.

    Returns:
        The count; one when nothing was said.

    Raises:
        ValueError: Never; unknown words count as one.
    """
    if not word:
        return 1
    head = word.split()[0]
    return int(head) if head.isdigit() else _NUMBER_WORDS.get(head, 1)


def parse_window(text: str, now: datetime) -> TimeWindow | None:
    """Find the time span a sentence names, if it names one.

    Args:
        text: What was said.
        now: The present, timezone-aware, in the person's own timezone.

    Returns:
        The window, never ending after ``now``; ``None`` when no time is named.

    Raises:
        ValueError: If ``now`` is not timezone-aware.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    said = text.lower()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)

    def day(offset: int, start: time = time(0), end: time | None = None) -> tuple:
        """Bound part of a day ``offset`` days from today.

        Args:
            offset: Days from today; negative is the past.
            start: Start of the part.
            end: End of the part; the whole rest of the day when omitted.

        Returns:
            The (since, until) pair, with until capped at now.

        Raises:
            OverflowError: If the offset leaves the calendar.
        """
        base = midnight + timedelta(days=offset)
        since = base.replace(hour=start.hour, minute=start.minute)
        until = base + timedelta(days=1) if end is None else datetime.combine(base, end, now.tzinfo)
        return since, min(until, now)

    if match := _PART.search(said):
        start, end = _PARTS[match[2]]
        return TimeWindow(*day(0 if match[1] == "this" else -1, start, end), label=match[0])
    if "last night" in said:
        since = (midnight - timedelta(days=1)).replace(hour=_EVENING.hour)
        return TimeWindow(since, min(midnight.replace(hour=5), now), "last night")
    if "before lunch" in said:
        return TimeWindow(*day(0, time(0), _NOON), label="before lunch")
    if "tonight" in said or "this evening" in said:
        return TimeWindow(*day(0, _EVENING), label="this evening")
    if "since yesterday" in said:
        return TimeWindow(midnight - timedelta(days=1), now, "since yesterday")
    if "yesterday" in said:
        return TimeWindow(*day(-1), label="yesterday")
    if "today" in said or "so far" in said:
        return TimeWindow(*day(0), label="today")
    if "this week" in said:
        return TimeWindow(midnight - timedelta(days=now.weekday()), now, "this week")
    if "last week" in said:
        monday = midnight - timedelta(days=now.weekday())
        return TimeWindow(monday - timedelta(weeks=1), monday, "last week")
    if match := _AGO.search(said):
        span = _UNIT[match[2]] * _count(match[1])
        if match[2] == "hour":
            return TimeWindow(now - span - _UNIT["hour"], now - span + _UNIT["hour"], match[0])
        target = midnight - span
        return TimeWindow(target, min(target + _UNIT[match[2]], now), match[0])
    if match := _PAST_SPAN.search(said):
        return TimeWindow(now - _UNIT[match[2]] * _count(match[1]), now, match[0])
    if match := _DAY.search(said):
        # The most recent such day; today only counts when "last" was not said.
        back = (now.weekday() - _WEEKDAYS.index(match[2])) % 7
        back = 7 if back == 0 and match[1] == "last" else back
        start = midnight - timedelta(days=back)
        until = now if match[1] == "since" else min(start + timedelta(days=1), now)
        return TimeWindow(start, until, match[0])
    return None
