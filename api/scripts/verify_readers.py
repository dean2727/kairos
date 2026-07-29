"""N4 acceptance check: readers under budget, tier skipping, null prosody.

Run with no network access needed (the OpenRouter client is mocked):

    cd api && uv run python scripts/verify_readers.py

Checks, per the N4 acceptance criteria:
    1. ``extract_features`` returns under the hard reader timeout.
    2. The trait-conditioned interpretation run is provably skipped when no
       traits are retrieved.
    3. Null prosody timings produce absent features, not zeros.
    4. A hung LLM client degrades every LLM feature to zero-reliability
       priors, still returning near the budget.
"""

import asyncio
import logging
import sys
import time

from pydantic import BaseModel

from kairos.config import bandit_settings
from kairos.decision.readers import BaselineStat, ProsodyTimings, ReaderInput, extract_features
from kairos.decision.readers_llm import InterpretationSamples, StakesLabel
from kairos.logging_conf import setup_logging

logger = logging.getLogger(__name__)

_PROSODY_KEYS = ("pause", "speech_rate", "filler_rate", "response_latency")


class VerificationError(Exception):
    """Raised when an acceptance condition does not hold."""


class MockReaderClient:
    """Instant canned-response LLM client that records every call name."""

    def __init__(self) -> None:
        """Start with an empty call log.

        Returns:
            None.

        Raises:
            TypeError: Never.
        """
        self.calls: list[str] = []

    async def complete_structured(
        self, prompt: str, response_model: type[BaseModel], call_name: str
    ) -> BaseModel:
        """Return a canned structured reply for the requested schema.

        Args:
            prompt: Rendered prompt (ignored).
            response_model: Expected reply schema.
            call_name: Reader call name; recorded for assertions.

        Returns:
            A valid instance of ``response_model``.

        Raises:
            VerificationError: If an unexpected schema is requested.
        """
        self.calls.append(call_name)
        if response_model is InterpretationSamples:
            return InterpretationSamples(
                interpretations=[
                    "The user wants to cancel tomorrow's gym session.",
                    "The user is venting about skipping the gym.",
                    "The user is asking whether skipping once matters.",
                ]
            )
        if response_model is StakesLabel:
            return StakesLabel(stakes="moderate")
        raise VerificationError(f"unexpected response model: {response_model}")


class HangingReaderClient:
    """LLM client that never answers — exercises the timeout-degrade path."""

    async def complete_structured(
        self, prompt: str, response_model: type[BaseModel], call_name: str
    ) -> BaseModel:
        """Sleep far past the reader budget.

        Args:
            prompt: Rendered prompt (ignored).
            response_model: Expected reply schema (ignored).
            call_name: Reader call name (ignored).

        Returns:
            Never returns within budget.

        Raises:
            asyncio.CancelledError: When the timeout cancels the call.
        """
        await asyncio.sleep(30.0)
        raise VerificationError("hanging client was awaited to completion")


def _check(label: str, condition: bool) -> None:
    """Assert one acceptance condition.

    Args:
        label: Human-readable name of the check.
        condition: The condition that must hold.

    Raises:
        VerificationError: If the condition is false.
    """
    if not condition:
        raise VerificationError(f"check failed: {label}")
    logger.info("ok: %s", label)


def _base_input(**overrides: object) -> ReaderInput:
    """Build a fully populated ReaderInput, with per-check overrides.

    Args:
        **overrides: Field overrides applied on top of the full fixture.

    Returns:
        The constructed ``ReaderInput``.

    Raises:
        pydantic.ValidationError: If an override has the wrong type.
    """
    fields: dict = {
        "transcript": "ugh, i skipped the gym again... should i just cancel tomorrow too?",
        "facts": ["Committed to gym 3x/week.", "Skipped twice this month."],
        "traits": ["Prefers direct challenge over reassurance."],
        "prosody": ProsodyTimings(
            pause_before_ms=900.0,
            speech_rate_wpm=140.0,
            filler_rate=0.12,
            response_latency_ms=1400.0,
            session_latency_median_ms=1100.0,
            session_latency_jitter_ms=220.0,
        ),
        "turn_count": 7,
        "rephrase_rate": 0.25,
        "baselines": {
            "pause": BaselineStat(mean=600.0, std=200.0),
            "speech_rate": BaselineStat(mean=150.0, std=20.0),
            "filler_rate": BaselineStat(mean=0.08, std=0.03),
            "response_latency": BaselineStat(mean=50.0, std=120.0),
            "turn_count": BaselineStat(mean=10.0, std=4.0),
            "rephrase_rate": BaselineStat(mean=0.1, std=0.05),
        },
    }
    fields.update(overrides)
    return ReaderInput(**fields)


async def main() -> None:
    """Run all N4 acceptance checks against mocked clients.

    Raises:
        VerificationError: If any acceptance condition fails.
        kairos.config.ConfigError: If bandit settings fail validation.
    """
    timeout_ms = bandit_settings().reader_timeout_ms

    # 1. Full input returns under the hard timeout with the full chain.
    client = MockReaderClient()
    started = time.perf_counter()
    features = await extract_features(_base_input(), client=client)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info("full extraction took %.1fms (budget %dms)", elapsed_ms, timeout_ms)
    _check("returns under timeout", elapsed_ms < timeout_ms)
    expected = {"u_evidence", "u_facts", "u_traits", "gap_facts", "gap_traits", "stakes"}
    _check("divergence chain + stakes present", expected <= set(features))
    _check("stakes mapped to numeric", features["stakes"].value == 0.5)
    _check("prosody slots populated", all(key in features for key in _PROSODY_KEYS))
    _check(
        "prosody reliability jitter-discounted",
        all(features[key].reliability < 1.0 for key in _PROSODY_KEYS),
    )
    _check("idiographic z-scores present", {"turn_count_z", "rephrase_rate_z"} <= set(features))

    # 2. No traits -> the trait-conditioned run never fires.
    client = MockReaderClient()
    features = await extract_features(_base_input(traits=[]), client=client)
    _check(
        "trait-conditioned call skipped",
        not any(name.startswith("interpretation_traits") for name in client.calls),
    )
    _check(
        "trait features absent",
        "u_traits" not in features and "gap_traits" not in features,
    )
    _check(
        "fact tier still ran",
        "interpretation_facts" in client.calls and "u_facts" in features,
    )

    # 3. Null prosody timings -> absent features, not zeros.
    client = MockReaderClient()
    features = await extract_features(_base_input(prosody=None), client=client)
    _check(
        "null prosody yields absent features",
        not any(key in features for key in _PROSODY_KEYS),
    )

    # 4. Hung LLM -> degrade to zero-reliability priors near the budget.
    started = time.perf_counter()
    features = await extract_features(_base_input(), client=HangingReaderClient())
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info("degraded extraction took %.1fms (budget %dms)", elapsed_ms, timeout_ms)
    _check("timeout degrade returns near budget", elapsed_ms < timeout_ms * 2)
    _check(
        "degraded LLM features are zero-reliability priors",
        all(
            features[name].reliability == 0.0
            for name in ("u_evidence", "u_facts", "u_traits", "stakes")
        ),
    )
    _check("local features survive degradation", "turn_count" in features)

    logger.info("all N4 reader checks passed")


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("verification failed")
        sys.exit(1)
