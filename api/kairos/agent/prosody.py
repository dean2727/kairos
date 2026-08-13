"""Turn timing: Deepgram word timings into the N4 prosody slots (N9).

Everything here is idiographic. Baselines are this user's own running
statistics within the session, response latency is centered on the session
median before it is z-scored (connectivity shifts a whole session together;
hesitation is the within-session deviation), and an unmeasured signal stays
absent rather than becoming a zero that looks like data.

Cross-session baselines arrive with the memory layer (N12); until then the
session is the only history there is, so a first turn legitimately has none.
"""

import logging
import statistics
import time
from dataclasses import dataclass, field

from pipecat.frames.frames import TranscriptionFrame

from kairos.agent.acoustic import AcousticSnapshot
from kairos.agent.errors import TranscriptTimingError
from kairos.decision.readers_types import BaselineStat, ProsodyTimings

logger = logging.getLogger(__name__)

# Deepgram's documented filler-word vocabulary; it only ever emits these
# spellings, so exact matching after normalization is complete.
FILLER_WORDS = frozenset({"uh", "um", "mhmm", "mm-mm", "uh-uh", "uh-huh", "nuh-uh"})

# Signals that carry a per-user baseline; names match the N4 reader contract.
_BASELINE_SIGNALS = (
    "pause",
    "speech_rate",
    "filler_rate",
    "response_latency",
    "turn_completion",
    "completion_trend",
    "incomplete_pauses",
    "longest_mid_turn_pause",
    "loudness_mean",
    "loudness_variance",
    "terminal_loudness_slope",
    "voiced_ratio",
)

_MS_PER_S = 1000.0
_SECONDS_PER_MINUTE = 60.0


@dataclass
class TranscriptWord:
    """One word with its audio-stream timings, in seconds."""

    text: str
    start: float
    end: float


@dataclass
class _TurnTiming:
    """Mutable timing state for the turn currently being spoken."""

    words: list[TranscriptWord] = field(default_factory=list)
    segment_start: float | None = None
    opened_at: float | None = None
    closed_at: float | None = None


def _normalize(word: str) -> str:
    """Normalize a transcript word for filler matching.

    Args:
        word: Raw word as Deepgram emitted it.

    Returns:
        Lowercased word stripped of surrounding punctuation.

    Raises:
        AttributeError: If ``word`` is not a string.
    """
    return word.lower().strip(".,!?;:\"'")


def extract_words(frame: TranscriptionFrame) -> tuple[list[TranscriptWord], float | None]:
    """Pull word timings and the segment start out of a transcription frame.

    Args:
        frame: A final transcription frame from the Deepgram service.

    Returns:
        Tuple of the frame's words and the segment's stream-relative start
        time in seconds. Both are empty/``None`` when the provider attached no
        timing payload.

    Raises:
        TranscriptTimingError: If a timing payload is present but malformed.
    """
    result = frame.result
    if result is None:
        return [], None
    try:
        alternatives = result.channel.alternatives
        raw_words = alternatives[0].words if alternatives else []
        words = [
            TranscriptWord(text=_normalize(word.word), start=float(word.start), end=float(word.end))
            for word in raw_words or []
        ]
        segment_start = None if result.start is None else float(result.start)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        logger.exception("could not read word timings from transcription payload")
        raise TranscriptTimingError(f"malformed transcription timing payload: {exc}") from exc
    return words, segment_start


class SessionTimingTracker:
    """Per-session timing state feeding the prosody slots and latency budget.

    Holds the wall-clock marks the transport gives us (bot stopped speaking,
    push-to-talk opened and closed) plus the word timings Deepgram attaches to
    each final transcript, and turns them into a :class:`ProsodyTimings` per
    turn with the running baselines to interpret it against.
    """

    def __init__(self) -> None:
        """Start an empty session.

        Raises:
            MemoryError: Effectively never.
        """
        self._turn = _TurnTiming()
        self._samples: dict[str, list[float]] = {name: [] for name in _BASELINE_SIGNALS}
        self._latencies_ms: list[float] = []
        self._first_audio_ms: list[float] = []
        self._bot_stopped_at: float | None = None

    def note_bot_stopped_speaking(self) -> None:
        """Mark when the bot finished speaking, for the next response latency.

        Raises:
            OSError: If the monotonic clock is unavailable (effectively never).
        """
        self._bot_stopped_at = time.monotonic()

    def open_turn(self) -> None:
        """Begin a new user turn (push-to-talk pressed).

        Raises:
            OSError: If the monotonic clock is unavailable (effectively never).
        """
        self._turn = _TurnTiming(opened_at=time.monotonic())

    def close_turn(self) -> None:
        """End the current user turn (push-to-talk released).

        Raises:
            OSError: If the monotonic clock is unavailable (effectively never).
        """
        self._turn.closed_at = time.monotonic()

    def observe_transcript(self, frame: TranscriptionFrame) -> None:
        """Fold one final transcript's word timings into the current turn.

        Args:
            frame: The final transcription frame.

        Raises:
            TranscriptTimingError: If the timing payload is malformed.
        """
        words, segment_start = extract_words(frame)
        if segment_start is not None and self._turn.segment_start is None:
            self._turn.segment_start = segment_start
        self._turn.words.extend(words)

    def record_first_audio_latency(self) -> float | None:
        """Record speech-end to first-audio for the turn just answered.

        Returns:
            The measured latency in milliseconds, or ``None`` when the turn's
            speech end was never marked.

        Raises:
            OSError: If the monotonic clock is unavailable (effectively never).
        """
        if self._turn.closed_at is None:
            return None
        latency_ms = (time.monotonic() - self._turn.closed_at) * _MS_PER_S
        self._first_audio_ms.append(latency_ms)
        return latency_ms

    def first_audio_percentile(
        self, percentile: float = 0.95, *, cold_start_allowance_ms: float = 0.0
    ) -> float | None:
        """Report a percentile of the session's speech-end to first-audio times.

        Args:
            percentile: Fraction in ``(0, 1]``.
            cold_start_allowance_ms: Grace subtracted from the session's first
                sample only, so one-time connection/warmup costs on turn 0 do
                not read as a steady-state budget violation.

        Returns:
            The percentile in milliseconds, or ``None`` with no samples.

        Raises:
            ValueError: If ``percentile`` is outside ``(0, 1]``.
        """
        if not 0.0 < percentile <= 1.0:
            raise ValueError(f"percentile must be in (0, 1]: {percentile!r}")
        if not self._first_audio_ms:
            return None
        first, *rest = self._first_audio_ms
        samples = [max(0.0, first - cold_start_allowance_ms), *rest]
        ordered = sorted(samples)
        index = min(len(ordered) - 1, int(round(percentile * len(ordered))) - 1)
        return ordered[max(index, 0)]

    def _response_latency_ms(self) -> float | None:
        """Compute how long the user took to start answering.

        Returns:
            Milliseconds from the bot falling silent to the mic opening, or
            ``None`` if the bot has not spoken yet this session.

        Raises:
            TypeError: If the recorded marks are not numeric.
        """
        if self._bot_stopped_at is None or self._turn.opened_at is None:
            return None
        return (self._turn.opened_at - self._bot_stopped_at) * _MS_PER_S

    def _session_median_ms(self) -> float | None:
        """Return the session's median response latency so far.

        Returns:
            The median in milliseconds, or ``None`` before any sample.

        Raises:
            statistics.StatisticsError: Never; the empty case is guarded.
        """
        return statistics.median(self._latencies_ms) if self._latencies_ms else None

    def _session_jitter_ms(self) -> float | None:
        """Return the session's response-latency spread so far.

        Returns:
            Population standard deviation in milliseconds, or ``None`` with
            fewer than two samples.

        Raises:
            statistics.StatisticsError: Never; the short cases are guarded.
        """
        if len(self._latencies_ms) < 2:
            return None
        return statistics.pstdev(self._latencies_ms)

    def prosody(self, acoustic: AcousticSnapshot | None = None) -> ProsodyTimings:
        """Measure the prosody slots for the turn as it currently stands.

        Pure: safe to call for a speculative read mid-utterance and again on
        the final transcript. Only :meth:`commit` folds a measurement into the
        session statistics. Every slot is ``None`` unless it was actually
        measured.

        Returns:
            The turn's :class:`ProsodyTimings`.

        Raises:
            TypeError: If accumulated timings are not numeric.
        """
        words = self._turn.words
        pause_before_ms = None
        speech_rate_wpm = None
        filler_rate = None
        if words and self._turn.segment_start is not None:
            pause_before_ms = max(0.0, (words[0].start - self._turn.segment_start) * _MS_PER_S)
        if len(words) >= 2:
            span_s = words[-1].end - words[0].start
            if span_s > 0:
                speech_rate_wpm = len(words) / span_s * _SECONDS_PER_MINUTE
        if words:
            filler_rate = sum(word.text in FILLER_WORDS for word in words) / len(words)

        snapshot = acoustic or AcousticSnapshot()
        return ProsodyTimings(
            pause_before_ms=pause_before_ms,
            speech_rate_wpm=speech_rate_wpm,
            filler_rate=filler_rate,
            response_latency_ms=self._response_latency_ms(),
            session_latency_median_ms=self._session_median_ms(),
            session_latency_jitter_ms=self._session_jitter_ms(),
            turn_completion_confidence=snapshot.completion_confidence,
            completion_confidence_trend=snapshot.completion_confidence_trend,
            incomplete_pause_count=snapshot.incomplete_pause_count,
            longest_mid_turn_pause_ms=snapshot.longest_mid_turn_pause_ms,
            loudness_mean_dbfs=snapshot.loudness_mean_dbfs,
            loudness_variance=snapshot.loudness_variance,
            terminal_loudness_slope=snapshot.terminal_loudness_slope,
            voiced_ratio=snapshot.voiced_ratio,
        )

    def commit(self, timings: ProsodyTimings) -> None:
        """Fold one turn's measurements into the session's running statistics.

        Called once per turn, with the measurement taken from the final
        transcript, so the next turn is read against a baseline that includes
        this one and a discarded speculative read leaves no trace.

        Args:
            timings: The turn's measured prosody.

        Raises:
            TypeError: If a timing field is neither a number nor ``None``.
        """
        for name, value in (
            ("pause", timings.pause_before_ms),
            ("speech_rate", timings.speech_rate_wpm),
            ("filler_rate", timings.filler_rate),
            ("turn_completion", timings.turn_completion_confidence),
            ("completion_trend", timings.completion_confidence_trend),
            ("incomplete_pauses", timings.incomplete_pause_count),
            ("longest_mid_turn_pause", timings.longest_mid_turn_pause_ms),
            ("loudness_mean", timings.loudness_mean_dbfs),
            ("loudness_variance", timings.loudness_variance),
            ("terminal_loudness_slope", timings.terminal_loudness_slope),
            ("voiced_ratio", timings.voiced_ratio),
        ):
            if value is not None:
                self._samples[name].append(value)
        latency_ms = timings.response_latency_ms
        if latency_ms is not None:
            median_ms = timings.session_latency_median_ms
            self._latencies_ms.append(latency_ms)
            # The baseline is over centered values because that is the form the
            # reader z-scores; see kairos.decision.readers_prosody.
            self._samples["response_latency"].append(latency_ms - (median_ms or latency_ms))

    def baselines(self) -> dict[str, BaselineStat]:
        """Return this user's running baselines for the signals seen so far.

        Returns:
            Mapping of signal name to :class:`BaselineStat`; signals with fewer
            than two samples are absent, so the reader discounts their
            reliability instead of standardizing against noise.

        Raises:
            statistics.StatisticsError: Never; short samples are skipped.
        """
        return {
            name: BaselineStat(mean=statistics.fmean(values), std=statistics.pstdev(values))
            for name, values in self._samples.items()
            if len(values) >= 2
        }

    def transcript_word_count(self) -> int:
        """Return how many timed words the current turn accumulated.

        Returns:
            The word count (zero when the provider attached no timings).

        Raises:
            TypeError: Never.
        """
        return len(self._turn.words)

    def filler_count(self) -> int:
        """Return how many filler words the current turn contained.

        Returns:
            The filler count; zero words means zero fillers.

        Raises:
            TypeError: Never.
        """
        return sum(word.text in FILLER_WORDS for word in self._turn.words)
