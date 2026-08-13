"""Timing-based prosody slots: pause, speech rate, filler rate, latency.

Scoped subset per the plan — timings only; pitch/energy need raw audio and
are post-MVP. Everything is z-scored against the user's own baselines, never
population norms, and null timings yield absent features, never zeros.
"""

import logging

from kairos.decision.readers_local import z_feature
from kairos.decision.readers_types import BaselineStat, FeatureVector, ProsodyTimings
from kairos.models import FeatureValue

logger = logging.getLogger(__name__)


def _jitter_discount(timings: ProsodyTimings) -> float:
    """Compute the within-session jitter reliability discount.

    Jitter is expressed as a fraction of the session's median latency so the
    discount is dimensionless and needs no magic scale constant.

    Args:
        timings: This turn's prosody measurements.

    Returns:
        A multiplier in ``(0, 1]``; ``1.0`` when jitter is unmeasured.

    Raises:
        ZeroDivisionError: Never — guarded by the median check.
    """
    jitter = timings.session_latency_jitter_ms
    median = timings.session_latency_median_ms
    if jitter is None or median is None or median <= 0.0:
        return 1.0
    return 1.0 / (1.0 + jitter / median)


def prosody_features(
    timings: ProsodyTimings | None, baselines: dict[str, BaselineStat]
) -> FeatureVector:
    """Compute prosody feature slots for one turn.

    Args:
        timings: Word-timing measurements; ``None`` (pre-N9, or no audio)
            yields an empty vector — absent features, not fake zeros.
        baselines: This user's running baselines, keyed by feature name
            (``pause``, ``speech_rate``, ``filler_rate``, ``response_latency``).

    Returns:
        Feature vector with only the measured slots populated; reliability
        on every slot is discounted by within-session jitter.

    Raises:
        TypeError: If a timing field holds a non-numeric value.
    """
    if timings is None:
        return {}
    discount = _jitter_discount(timings)
    features: FeatureVector = {}
    direct = (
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
    )
    features.update(
        {
            name: _discounted(z_feature(value, baselines[name]), discount)
            for name, value in direct
            if value is not None and name in baselines
        }
    )
    # Latency centers on the session median first: connectivity shifts a whole
    # session together, hesitation is the within-session deviation. Without a
    # baseline the centered millisecond count would look like a z-score.
    latency_baseline = baselines.get("response_latency")
    if (
        timings.response_latency_ms is not None
        and timings.session_latency_median_ms is not None
        and latency_baseline is not None
    ):
        centered = timings.response_latency_ms - timings.session_latency_median_ms
        features["response_latency"] = _discounted(z_feature(centered, latency_baseline), discount)
    return features


def _discounted(feature: FeatureValue, discount: float) -> FeatureValue:
    """Apply a reliability discount to one feature value.

    Args:
        feature: The undiscounted feature.
        discount: Multiplier in ``(0, 1]``.

    Returns:
        The same value with reliability scaled by ``discount``.

    Raises:
        pydantic.ValidationError: If the scaled reliability is non-numeric.
    """
    return FeatureValue(value=feature.value, reliability=feature.reliability * discount)
