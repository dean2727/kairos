"""OpenRouter client and prompt loader for the digest LLM calls.

Same shape as the reader client (structured output via Pydantic, injectable
for tests) but on the offline path: deterministic settings (temperature 0,
fixed seed), the digest/judge model slug, and a bigger token budget.
"""

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from kairos.config import OpenRouterSettings, openrouter_settings
from kairos.memory.errors import (
    DigestCallError,
    DigestParseError,
    DigestPromptNotFoundError,
    DigestPromptRenderError,
)
from kairos.memory.settings import MemorySettings, memory_settings

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent / "prompts"

T = TypeVar("T", bound=BaseModel)


@lru_cache
def load_memory_prompt(name: str) -> str:
    """Load a versioned memory prompt template.

    Args:
        name: Prompt file stem (e.g. ``"fact_extraction"``).

    Returns:
        The prompt template text with ``str.format`` placeholders.

    Raises:
        DigestPromptNotFoundError: If ``prompts/<name>.md`` does not exist.
    """
    path = _PROMPTS_DIR / f"{name}.md"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.exception("memory prompt file missing or unreadable: %s", path)
        raise DigestPromptNotFoundError(f"prompt not found: {path}") from exc


def render_memory_prompt(name: str, **fields: object) -> str:
    """Load a memory prompt and fill its placeholders.

    Catches the brace footgun (literal ``{...}`` in few-shot examples) and
    missing keys as a digest error with the prompt name attached, instead of
    a bare mid-pipeline ``KeyError``.

    Args:
        name: Prompt file stem (e.g. ``"trait_reflection"``).
        **fields: Values for the template's ``str.format`` placeholders.

    Returns:
        The fully rendered prompt text.

    Raises:
        DigestPromptNotFoundError: If the prompt file is missing.
        DigestPromptRenderError: If a placeholder is missing or the template
            contains unescaped braces that ``str.format`` cannot parse
            (wraps ``KeyError`` / ``IndexError`` / ``ValueError``).
    """
    template = load_memory_prompt(name)
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError) as exc:
        logger.exception("memory prompt %s failed to render with keys %s", name, sorted(fields))
        raise DigestPromptRenderError(
            f"prompt {name} failed to render (keys={sorted(fields)}): {exc}"
        ) from exc


class DigestLLMClient(Protocol):
    """The minimal LLM surface the digest needs; implement it to inject a mock."""

    async def complete_structured(self, prompt: str, response_model: type[T], call_name: str) -> T:
        """Run one completion and parse the reply into ``response_model``.

        Args:
            prompt: Fully rendered prompt text.
            response_model: Pydantic model the reply must conform to.
            call_name: Stable name for logging/metrics (e.g. ``"facts"``).

        Returns:
            The parsed ``response_model`` instance.

        Raises:
            DigestCallError: If the underlying call fails.
            DigestParseError: If the reply does not match the schema.
        """
        ...


class OpenRouterDigestClient:
    """Async OpenRouter chat client for the nightly derivation calls."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        settings: MemorySettings | None = None,
        openrouter: OpenRouterSettings | None = None,
    ) -> None:
        """Wrap an httpx client for digest calls.

        Args:
            http: Async HTTP client (injected so tests can mock transport).
            settings: Memory settings; loaded from env when omitted.
            openrouter: OpenRouter settings; loaded from env when omitted.

        Raises:
            kairos.config.ConfigError: If settings must be loaded and the
                required environment variables are missing.
        """
        self._http = http
        self._settings = settings or memory_settings()
        self._openrouter = openrouter or openrouter_settings()

    @property
    def model(self) -> str:
        """The model slug the digest calls run on.

        Returns:
            ``KAIROS_MODEL_DIGEST`` when set, else the night-judge slug.

        Raises:
            AttributeError: Never; both settings objects are validated.
        """
        return self._settings.model or self._openrouter.model_judge

    async def complete_structured(self, prompt: str, response_model: type[T], call_name: str) -> T:
        """POST one chat completion and parse the reply.

        Args:
            prompt: Fully rendered prompt text.
            response_model: Pydantic model the reply must conform to.
            call_name: Stable name for logging/metrics.

        Returns:
            The parsed ``response_model`` instance.

        Raises:
            DigestCallError: On transport errors or non-2xx status.
            DigestParseError: If the reply is missing or fails validation.
        """
        payload = {
            "model": self.model,
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
            # Best-effort determinism: honored by providers that support it.
            "seed": self._settings.seed,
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
        headers = {"Authorization": f"Bearer {self._openrouter.api_key.get_secret_value()}"}
        started = time.perf_counter()
        try:
            response = await self._http.post(
                f"{self._openrouter.base_url}/chat/completions", json=payload, headers=headers
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            logger.exception("openrouter digest call failed: %s", call_name)
            raise DigestCallError(f"call {call_name} failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = data.get("usage") or {}
        logger.info(
            "digest call=%s model=%s latency_ms=%.1f prompt_tokens=%s completion_tokens=%s",
            call_name,
            self.model,
            latency_ms,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        try:
            content = data["choices"][0]["message"]["content"]
            return response_model.model_validate_json(content)
        except (KeyError, IndexError, TypeError, ValidationError) as exc:
            logger.exception("openrouter digest reply unparseable: %s", call_name)
            raise DigestParseError(f"call {call_name} reply invalid: {exc}") from exc


@lru_cache
def default_digest_client() -> OpenRouterDigestClient:
    """Build and cache the process-wide digest client.

    Returns:
        A shared client over one connection-pooling ``httpx.AsyncClient``.

    Raises:
        kairos.config.ConfigError: If OpenRouter env vars are missing.
    """
    return OpenRouterDigestClient(httpx.AsyncClient())
