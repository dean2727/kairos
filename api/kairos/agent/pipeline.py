"""The realtime voice pipeline for one session (N8, wired for N9).

Daily transport in, Deepgram STT, the decision layer, OpenRouter, ElevenLabs,
Daily transport out. On the web page, turn boundaries come from the client's
talk toggle when push-to-talk is on, so endpointing is deterministic. In
``auto`` sessions (the desk robot) the client opens turns and Smart Turn closes
them. In ``open_mic`` sessions (the web page, hands-free) the microphone stays
on and Kairos opens the turn too, when it hears speech.
"""

import logging
from typing import Any

from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.turns.user_start import ExternalUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from pydantic import ValidationError

from kairos.agent.auto_turn import AutoTurnEnder, load_turn_models
from kairos.agent.decision_processor import DecisionProcessor, ResponseRecorder
from kairos.agent.dev_tools import dev_tools
from kairos.agent.lookups import LookupCoordinator, LookupWatcher
from kairos.agent.messages import PushToTalkMessage, PushToTalkState, TurnMode
from kairos.agent.notify import DailyStateNotifier
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.session import AgentSession, PriorTurn
from kairos.agent.settings import AgentSettings, agent_settings
from kairos.agent.signals import TurnRecorder
from kairos.agent.stt import build_stt_service
from kairos.agent.tools import VoiceTool
from kairos.agent.turn_gate import TurnGate
from kairos.agent.workspace_tools import context_tools
from kairos.config import OpenRouterSettings, VoiceSettings, openrouter_settings, voice_settings
from kairos.context.errors import ContextError
from kairos.context.session import ContextSession
from kairos.context.settings import context_settings
from kairos.decision.readers_llm import ReaderLLMClient
from kairos.repository import Repository
from kairos.sensei import SenseiCorpus

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0


def _build_llm(models: OpenRouterSettings) -> OpenRouterLLMService:
    """Build the main conversational model service.

    Args:
        models: OpenRouter settings supplying the key, slug, temperature, and
            token cap.

    Returns:
        The configured :class:`OpenRouterLLMService`. Its system instruction is
        left unset on purpose: the decision layer supplies one per turn.

    Raises:
        kairos.config.ConfigError: If OpenRouter settings are missing.
    """
    return OpenRouterLLMService(
        api_key=models.api_key.get_secret_value(),
        base_url=models.base_url,
        settings=OpenRouterLLMService.Settings(
            model=models.model_main,
            temperature=models.main_temperature,
            max_tokens=models.main_max_tokens,
        ),
    )


def _build_tts(*, settings: AgentSettings, keys: VoiceSettings) -> ElevenLabsTTSService:
    """Build the streaming TTS service.

    Sentence-boundary aggregation is pipecat's default and stays on: synthesis
    starts at the first sentence instead of waiting for the full response.

    Args:
        settings: Agent settings supplying the model slug and output rate.
        keys: Voice credentials.

    Returns:
        The configured :class:`ElevenLabsTTSService`.

    Raises:
        kairos.config.ConfigError: If voice settings are missing.
    """
    return ElevenLabsTTSService(
        api_key=keys.elevenlabs_api_key.get_secret_value(),
        voice_id=keys.elevenlabs_voice_id,
        sample_rate=settings.audio_out_sample_rate,
        settings=ElevenLabsTTSService.Settings(model=settings.elevenlabs_model),
    )


def _prior_messages(history: tuple[PriorTurn, ...]) -> list[dict[str, str]]:
    """Turn a continued conversation's earlier turns into model context.

    Args:
        history: The earlier turns, oldest first.

    Returns:
        User and assistant messages in order. A turn nobody spoke on (a lookup
        Kairos reported unprompted) contributes only its assistant message.

    Raises:
        AttributeError: If an item is not a :class:`PriorTurn`.
    """
    return [
        {"role": role, "content": text}
        for turn in history
        for role, text in (("user", turn.said), ("assistant", turn.reply or ""))
        if text.strip()
    ]


async def _session_context() -> ContextSession | None:
    """Open the context plane for this session, if it is switched on.

    Returns:
        The session's view of Dean's workspace, or ``None`` when the sources
        are off or could not be set up. A broken registry file must not cost
        a conversation, so the session then runs without them.

    Raises:
        kairos.config.ConfigError: If context settings fail validation.
    """
    if not context_settings().context_sources:
        return None
    try:
        return await ContextSession.create()
    except ContextError:
        logger.exception("context sources could not be set up; running without them")
        return None


def _session_tools(settings: AgentSettings, context: ContextSession | None) -> list[VoiceTool]:
    """Collect the read-only tools this session offers the model.

    Args:
        settings: Agent settings saying whether the fake dev tools are on.
        context: The context plane, when its sources are on.

    Returns:
        The session's tools; empty when none are switched on.

    Raises:
        ValueError: If a tool is configured with an invalid value.
    """
    return [
        *(dev_tools(settings) if settings.tools_dev else []),
        *(context_tools(context) if context is not None else []),
    ]


def _user_aggregator_params(settings: AgentSettings) -> LLMUserAggregatorParams:
    """Configure turn aggregation for explicit talk toggles.

    Args:
        settings: Agent settings supplying the aggregation window.

    Returns:
        Aggregator params with external turn strategies and no VAD: the toggle
        is the turn boundary, so nothing needs to guess one.

    Raises:
        ValueError: If the configured aggregation window is negative.
    """
    if settings.turn_stop_aggregation_ms < 0:
        raise ValueError(
            f"turn_stop_aggregation_ms must be non-negative: {settings.turn_stop_aggregation_ms}"
        )
    return LLMUserAggregatorParams(
        user_turn_strategies=UserTurnStrategies(
            start=[ExternalUserTurnStartStrategy()],
            stop=[
                ExternalUserTurnStopStrategy(timeout=settings.turn_stop_aggregation_ms / _MS_PER_S)
            ],
        ),
        vad_analyzer=None,
        # The toggle already closed the turn; an audio-idle fallback would only
        # add a second, later way to end the same turn.
        audio_idle_timeout=0,
    )


async def run_session(
    session: AgentSession,
    repo: Repository,
    *,
    settings: AgentSettings | None = None,
    voice: VoiceSettings | None = None,
    models: OpenRouterSettings | None = None,
    corpus: SenseiCorpus | None = None,
    reader_client: ReaderLLMClient | None = None,
    model_slug: str | None = None,
    greeting: str | None = None,
) -> None:
    """Join the room and run one conversation until the client leaves.

    Args:
        session: Identity and room details for this conversation.
        repo: Repository for theta, traces, and signals.
        settings: Agent settings; loaded from the environment when omitted.
        voice: Voice credentials; loaded from the environment when omitted.
        models: OpenRouter settings; loaded from the environment when omitted.
        corpus: Sensei corpus override for the decision layer.
        reader_client: Reader LLM client override (inject a mock in tests).
        model_slug: Calibration namespace override for the readers.
        greeting: Line spoken on join, overriding the configured one. Empty
            means the agent waits to be spoken to.

    Raises:
        kairos.config.ConfigError: If required settings are missing.
        kairos.agent.errors.SessionSetupError: If the pipeline cannot start.
    """
    agent = settings or agent_settings()
    keys = voice or voice_settings()
    llm_settings = models or openrouter_settings()
    opening = agent.greeting if greeting is None else greeting

    transport = DailyTransport(
        session.room_url,
        session.token,
        agent.bot_name,
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=agent.audio_in_sample_rate,
            audio_out_sample_rate=agent.audio_out_sample_rate,
            camera_out_enabled=False,
        ),
    )

    timing = SessionTimingTracker()
    recorder = TurnRecorder(user_id=session.user_id, repo=repo)
    workspace = await _session_context()
    tools = _session_tools(agent, workspace)
    # No tools means no coordinator and no watcher: the pipeline is as it was.
    lookups = (
        LookupCoordinator(
            tools=tools,
            user_id=session.user_id,
            session_id=session.session_id,
            repo=repo,
            recorder=recorder,
            timing=timing,
            settings=agent,
            corpus=corpus,
        )
        if tools
        else None
    )
    responses = ResponseRecorder(recorder=recorder)
    gate = TurnGate(
        timing=timing,
        events=recorder,
        notifier=DailyStateNotifier(transport),
        settings=agent,
        reply_pending=None if lookups is None else lookups.answer_pending,
        reply_text=responses.reply_so_far,
    )
    turn_enders: list[FrameProcessor] = []
    kairos_ends_turns = session.turn_mode is not TurnMode.PUSH_TO_TALK
    if kairos_ends_turns:
        vad, turn_analyzer = await load_turn_models(agent)
        turn_enders.append(
            AutoTurnEnder(
                gate=gate,
                vad=vad,
                turn_analyzer=turn_analyzer,
                opens_turns=session.turn_mode is TurnMode.OPEN_MIC,
                preroll_ms=agent.open_mic_preroll_ms,
            )
        )
    llm = _build_llm(llm_settings)
    decision = DecisionProcessor(
        user_id=session.user_id,
        session_id=session.session_id,
        repo=repo,
        timing=timing,
        recorder=recorder,
        settings=agent,
        corpus=corpus,
        reader_client=reader_client,
        model_slug=model_slug,
        lookups=lookups,
        llm=llm,
        context=workspace,
        first_turn_index=session.first_turn_index,
        heard=gate.hear_words,
        can_hold_silence=kairos_ends_turns,
    )
    after_llm: list[FrameProcessor] = [responses]
    prior = _prior_messages(session.history)
    if lookups is None:
        context = LLMContext(messages=prior)
    else:
        lookups.register(llm)
        context = LLMContext(messages=prior, tools=lookups.tools_schema())
        after_llm.append(LookupWatcher(lookups=lookups))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=_user_aggregator_params(agent)
    )

    pipeline = Pipeline(
        [
            transport.input(),
            gate,
            *turn_enders,
            build_stt_service(settings=agent, voice=keys),
            decision,
            user_aggregator,
            llm,
            *after_llm,
            _build_tts(settings=agent, keys=keys),
            transport.output(),
            assistant_aggregator,
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=agent.audio_in_sample_rate,
            audio_out_sample_rate=agent.audio_out_sample_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        # Zero means the session never ends itself; pipecat reads None as "no idle check".
        idle_timeout_secs=agent.idle_timeout_s or None,
        conversation_id=str(session.session_id),
    )

    @transport.event_handler("on_app_message")
    async def on_app_message(_transport: DailyTransport, message: Any, sender: str) -> None:
        """Move the turn boundary when the client's talk toggle changes state.

        A hands-free page sends only ``up``, when it mutes, so a turn left
        open at that moment is closed instead of waiting on audio that stopped.

        Args:
            _transport: The transport that received the message.
            message: Raw app message from the client.
            sender: Daily participant id of the sender.

        Raises:
            Exception: Never; malformed client input is logged and ignored.
        """
        try:
            command = PushToTalkMessage.model_validate(message)
        except ValidationError:
            logger.debug("ignoring unrecognized app message from %s: %r", sender, message)
            return
        if command.state is PushToTalkState.DOWN:
            await gate.press(wait_for_words=command.wait_for_words)
        else:
            await gate.release()

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(_transport: DailyTransport, participant: dict) -> None:
        """Greet the participant, if a greeting is configured.

        Args:
            _transport: The joined transport.
            participant: Daily participant record.

        Raises:
            Exception: Never; a failed greeting must not end the call.
        """
        logger.info("participant joined session %s: %s", session.session_id, participant.get("id"))
        if opening.strip():
            await worker.queue_frame(TTSSpeakFrame(opening.strip()))

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport: DailyTransport, participant: dict) -> None:
        """End the session when the person leaves.

        Args:
            _transport: The transport that lost the client.
            participant: Daily participant record.

        Raises:
            Exception: Never.
        """
        logger.info("client left session %s; ending", session.session_id)
        await worker.cancel(reason="client disconnected")

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()

    p95 = timing.first_audio_percentile(
        cold_start_allowance_ms=agent.first_audio_cold_start_extra_ms
    )
    logger.info(
        "session %s ended: speech-end to first-audio p95=%s budget=%dms "
        "(first turn granted +%dms cold start)",
        session.session_id,
        "n/a" if p95 is None else f"{p95:.0f}ms",
        agent.first_audio_budget_ms,
        agent.first_audio_cold_start_extra_ms,
    )
    if p95 is not None and p95 > agent.first_audio_budget_ms:
        logger.warning(
            "session %s exceeded the first-audio budget: p95=%.0fms > %dms",
            session.session_id,
            p95,
            agent.first_audio_budget_ms,
        )
