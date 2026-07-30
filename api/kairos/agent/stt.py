"""Deepgram STT wired for measurement, not readability (N8).

The transcript is input to the prosodic readers before it is prose, so this
module keeps disfluencies in: ``filler_words`` on, smart formatting and the
profanity filter off. A cleaned transcript would leave the filler-rate feature
reporting zero forever, and that failure is invisible by construction — hence
:func:`filler_words_query_param`, which the N8 verification asserts on.
"""

import logging

from pipecat.services.deepgram.stt import DeepgramSTTService

from kairos.agent.settings import AgentSettings, agent_settings
from kairos.config import VoiceSettings, voice_settings

logger = logging.getLogger(__name__)

_FILLER_WORDS_PARAM = "filler_words"


class KairosDeepgramSTTService(DeepgramSTTService):
    """Deepgram streaming STT that forces the ``filler_words`` query parameter.

    ``filler_words`` is a documented Deepgram streaming parameter, but the
    installed SDK's typed ``connect()`` does not expose it; the supported seam
    is ``request_options.additional_query_parameters``.
    """

    def __init__(self, *, filler_words: bool = True, **kwargs) -> None:
        """Wrap the Deepgram service with an explicit disfluency setting.

        Args:
            filler_words: Whether Deepgram should keep "um"/"uh" in transcripts.
            **kwargs: Forwarded to :class:`DeepgramSTTService`.

        Raises:
            ValueError: If the underlying service rejects the arguments.
        """
        super().__init__(**kwargs)
        self._filler_words = filler_words

    def _build_connect_kwargs(self) -> dict:
        """Add the ``filler_words`` query parameter to the Deepgram socket URL.

        Returns:
            Connect kwargs with ``request_options.additional_query_parameters``
            carrying ``filler_words``.

        Raises:
            AttributeError: If the upstream service changes its connect-kwargs
                contract (a pipecat upgrade would surface here first).
        """
        kwargs = super()._build_connect_kwargs()
        request_options = dict(kwargs.get("request_options") or {})
        query = dict(request_options.get("additional_query_parameters") or {})
        query[_FILLER_WORDS_PARAM] = str(self._filler_words).lower()
        request_options["additional_query_parameters"] = query
        kwargs["request_options"] = request_options
        return kwargs


def filler_words_query_param(service: KairosDeepgramSTTService) -> str | None:
    """Read back the ``filler_words`` value this service will connect with.

    Args:
        service: The configured STT service.

    Returns:
        The query-parameter value as a string, or ``None`` if absent.

    Raises:
        AttributeError: If the connect-kwargs contract changed upstream.
    """
    kwargs = service._build_connect_kwargs()
    return (
        kwargs.get("request_options", {})
        .get("additional_query_parameters", {})
        .get(_FILLER_WORDS_PARAM)
    )


def build_stt_service(
    *, settings: AgentSettings | None = None, voice: VoiceSettings | None = None
) -> KairosDeepgramSTTService:
    """Build the configured Deepgram STT service.

    Args:
        settings: Agent settings; loaded from the environment when omitted.
        voice: Voice-pipeline credentials; loaded from the environment when
            omitted.

    Returns:
        The configured :class:`KairosDeepgramSTTService`.

    Raises:
        kairos.config.ConfigError: If required environment variables are
            missing or fail validation.
    """
    agent = settings or agent_settings()
    keys = voice or voice_settings()
    return KairosDeepgramSTTService(
        api_key=keys.deepgram_api_key.get_secret_value(),
        sample_rate=agent.audio_in_sample_rate,
        filler_words=agent.deepgram_filler_words,
        settings=DeepgramSTTService.Settings(
            model=agent.deepgram_model,
            language=agent.deepgram_language,
            interim_results=True,
            punctuate=True,
            smart_format=agent.deepgram_smart_format,
            profanity_filter=agent.deepgram_profanity_filter,
        ),
    )
