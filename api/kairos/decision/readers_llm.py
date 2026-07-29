"""OpenRouter-backed readers: interpretation sampler and stakes classifier.

Every network call goes through an injectable ``ReaderLLMClient`` so tests can
mock the wire, and every output is parsed via Pydantic structured output —
free text is never parsed ad hoc. Prompts live in versioned files under
``prompts/``, never inline.
"""

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from kairos.config import OpenRouterSettings, openrouter_settings
from kairos.decision.readers_errors import (
    PromptNotFoundError,
    ReaderCallError,
    ReaderParseError,
)

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent / "prompts"

T = TypeVar("T", bound=BaseModel)

# Numeric encoding of the stakes label for the feature vector.
STAKES_NUMERIC = {"trivial": 0.0, "moderate": 0.5, "high": 1.0}


class InterpretationSamples(BaseModel):
    """Structured output: k paraphrases of what the user is asking for."""

    # extra="forbid" emits additionalProperties: false, required by strict mode.
    model_config = ConfigDict(extra="forbid")

    interpretations: list[str]


class StakesLabel(BaseModel):
    """Structured output: how costly a wrong move on this turn would be."""

    model_config = ConfigDict(extra="forbid")

    stakes: Literal["trivial", "moderate", "high"]


@lru_cache
def load_prompt(name: str) -> str:
    """Load a versioned prompt template from the prompts directory.

    Cached, so the sync file read happens once per process — never on the
    hot async path.

    Args:
        name: Prompt file stem (e.g. ``"interpretation"``).

    Returns:
        The prompt template text with ``str.format`` placeholders.

    Raises:
        PromptNotFoundError: If ``prompts/<name>.md`` does not exist.
    """
    path = _PROMPTS_DIR / f"{name}.md"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.exception("prompt file missing or unreadable: %s", path)
        raise PromptNotFoundError(f"prompt not found: {path}") from exc


class ReaderLLMClient(Protocol):
    """The minimal LLM surface the readers need; implement it to inject a mock."""

    async def complete_structured(self, prompt: str, response_model: type[T], call_name: str) -> T:
        """Run one completion and parse the reply into ``response_model``.

        Args:
            prompt: Fully rendered prompt text.
            response_model: Pydantic model the reply must conform to.
            call_name: Stable name for logging/metrics (e.g. ``"stakes"``).

        Returns:
            The parsed ``response_model`` instance.

        Raises:
            ReaderCallError: If the underlying call fails.
            ReaderParseError: If the reply does not match the schema.
        """
        ...


class OpenRouterReaderClient:
    """Thin async OpenRouter chat client with Pydantic structured outputs."""

    def __init__(self, http: httpx.AsyncClient, settings: OpenRouterSettings | None = None) -> None:
        """Wrap an httpx client for OpenRouter reader calls.

        Args:
            http: Async HTTP client (injected so tests can mock transport).
            settings: OpenRouter settings; loaded from env when omitted.

        Raises:
            kairos.config.ConfigError: If settings must be loaded and the
                required environment variables are missing.
        """
        self._http = http
        self._settings = settings or openrouter_settings()

    async def complete_structured(self, prompt: str, response_model: type[T], call_name: str) -> T:
        """POST one chat completion and parse the reply.

        Args:
            prompt: Fully rendered prompt text.
            response_model: Pydantic model the reply must conform to.
            call_name: Stable name for logging/metrics.

        Returns:
            The parsed ``response_model`` instance.

        Raises:
            ReaderCallError: On transport errors or non-2xx status.
            ReaderParseError: If the reply is missing or fails validation.
        """
        settings = self._settings
        payload = {
            "model": settings.model_reader,
            "temperature": settings.reader_temperature,
            "max_tokens": settings.reader_max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": call_name,
                    "strict": True,
                    "schema": response_model.model_json_schema(),
                },
            },
        }
        headers = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}
        started = time.perf_counter()
        try:
            response = await self._http.post(
                f"{settings.base_url}/chat/completions", json=payload, headers=headers
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            logger.exception("openrouter reader call failed: %s", call_name)
            raise ReaderCallError(f"call {call_name} failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = data.get("usage") or {}
        logger.info(
            "reader call=%s model=%s latency_ms=%.1f prompt_tokens=%s completion_tokens=%s",
            call_name,
            settings.model_reader,
            latency_ms,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        try:
            content = data["choices"][0]["message"]["content"]
            return response_model.model_validate_json(content)
        except (KeyError, IndexError, TypeError, ValidationError) as exc:
            logger.exception("openrouter reader reply unparseable: %s", call_name)
            raise ReaderParseError(f"call {call_name} reply invalid: {exc}") from exc


async def sample_interpretations(
    client: ReaderLLMClient, transcript: str, memory_block: str, k: int, tier: str
) -> list[str]:
    """Sample k paraphrases of the user's intent for one memory tier.

    Args:
        client: LLM client to call through.
        transcript: The user's latest turn.
        memory_block: Rendered memory context for this tier (may instruct
            the model that no memory exists).
        k: Number of paraphrases to request.
        tier: Tier name for logging (``evidence``/``facts``/``traits``).

    Returns:
        The sampled interpretation strings.

    Raises:
        PromptNotFoundError: If the interpretation prompt file is missing.
        ReaderCallError: If the LLM call fails.
        ReaderParseError: If the structured reply fails validation.
    """
    prompt = load_prompt("interpretation").format(
        k=k, transcript=transcript, memory_block=memory_block
    )
    result = await client.complete_structured(
        prompt, InterpretationSamples, f"interpretation_{tier}"
    )
    return result.interpretations


async def classify_stakes(
    client: ReaderLLMClient, transcript: str, facts_block: str
) -> StakesLabel:
    """Classify the stakes of one turn with a single cheap call.

    Args:
        client: LLM client to call through.
        transcript: The user's latest turn.
        facts_block: Rendered digest facts (empty string when none).

    Returns:
        The parsed stakes label.

    Raises:
        PromptNotFoundError: If the stakes prompt file is missing.
        ReaderCallError: If the LLM call fails.
        ReaderParseError: If the structured reply fails validation.
    """
    prompt = load_prompt("stakes").format(transcript=transcript, facts_block=facts_block)
    return await client.complete_structured(prompt, StakesLabel, "stakes")
