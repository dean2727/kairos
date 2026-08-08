---
prototype_id: "001"
title: "Current push-to-talk cascade"
status: "implemented baseline"
as_of: "2026-08-08"
source_commit: "ec3344d"
interaction_model: "explicit push-to-talk with barge-in"
transport: "Daily WebRTC"
orchestrator: "Pipecat PipelineWorker"
asr: "Deepgram nova-3-general"
response_model: "OpenRouter model selected by KAIROS_MODEL_MAIN"
tts: "ElevenLabs eleven_flash_v2_5"
memory: "Postgres + pgvector, session-cached MemoryStore"
---

# Prototype 001: Current push-to-talk cascade

This is the architecture implemented in the repository today. It deliberately
uses an explicit talk/stop control instead of inferring when the user is done.
That makes turn boundaries deterministic while Kairos's decision and memory
layers are being evaluated, but it is not yet the natural, hands-free
conversation proposed in the prior
[voice architecture exploration](https://cursor.com/agents/bc-019fe26e-3b01-7c4b-b9ed-13e32c8e1de1).

## HCI requirements mapped to technical decisions

| User need, ambiguity, or failure mode | Current technical decision | Consequence / improvement to evaluate |
| --- | --- | --- |
| It is ambiguous whether a user is done talking or is pausing to think while trying to get their thoughts out. | `TalkButton` and `useKairosSession` send explicit `kairos.ptt` `down`/`up` messages over Daily; `TurnGate` treats those edges as the only turn boundary. VAD is disabled with `vad_analyzer=None`. | No premature endpointing, but the user must operate a control. A later prototype should compare this baseline with Silero VAD plus `LocalSmartTurnAnalyzerV3`. |
| The mic should not listen before the user deliberately starts a turn. | `useKairosSession` acquires the mic at join for a fast first press, immediately calls `DailyCall.setLocalAudio(false)`, and opens it only on talk. | Strong privacy and control; less conversationally natural than an open-mic call. |
| Closing the mic can clip the last phoneme or word. | The browser sends `kairos.ptt: up` immediately but keeps local audio open for `MIC_CLOSE_DELAY_MS = 250`; the backend also allows `KAIROS_TURN_STOP_AGGREGATION_MS = 250` for late Deepgram finals. | Better transcript tails at the cost of a fixed post-stop settling window. |
| Users need honest feedback while the system is listening, deciding, generating, or speaking. | `DailyStateNotifier` publishes `idle`, `listening`, `deciding`, `responding`, and `speaking`; `turnReducer`, `Orb`, and `phaseLabel` render those states rather than presenting processing as silence. | The UI exposes pipeline delay, but it does not identify which stage is slow. |
| A user must be able to stop an unwanted or overly long response. | `canTalk()` permits a new turn while Kairos is deciding, responding, or speaking. `TurnGate.press()` calls `broadcast_interruption()`, flushes TTS, records `barge_in`, and moves directly to listening. | Barge-in is immediate and measurable; interruption is an event, not a persistent UI state. |
| Kairos should remember relevant history without letting an identity summary bias its interpretation of the current utterance. | `MemoryStore` retrieves facts and traits for `ReaderInput`; the latest narrative is excluded from readers and injected only into the final system prompt. Disputed facts are excluded. | Preserves the perception/expression boundary. Memory is cached for the session, so Mirror edits become visible on the next session. |
| Memory must not add an uncontrolled database lookup to every spoken turn. | `MemoryStore.load()` lazily loads facts, traits, and narrative once per session. Each turn performs one transcript embedding and in-process NumPy ranking; speculative retrieval starts after four interim words. | Steady-state turns avoid DB reads, but first-turn loading and per-turn embedding are not timed, and retrieval is sequential before `decide()`. |
| The response strategy should be chosen before generation starts. | `DecisionProcessor` sits between STT and `LLMContextAggregatorPair`, holds `UserStoppedSpeakingFrame`, resolves readers → calibration → constitution gate → Thompson-sampled arm → playbook, then sends `LLMUpdateSettingsFrame` before releasing the stop frame. | Prevents generation from racing ahead of memory and policy. If speculation misses, the reader timeout can dominate latency. |
| The system should continue speaking if personalization or persistence fails. | Memory failures produce an empty `TurnMemory`; decision failures release the turn using the previous system instruction; trace-write failures are logged without killing audio. | Voice remains available, though degraded operation is not surfaced to the user. |
| The transcript should retain speech evidence useful for later learning. | `KairosDeepgramSTTService` enables interim results and filler words, disables smart formatting and profanity filtering, and `ResponseRecorder` stores the generated response beside the final transcript. | Better behavioral evidence and replayability; raw transcripts may be less readable. |

## Implemented components

| Concern | Concrete component |
| --- | --- |
| Browser session and audio | `useKairosSession`, `DailyCall`, `TalkButton`, `turnReducer` |
| Realtime transport | `@daily-co/daily-js`; Pipecat `DailyTransport` |
| Turn boundary and interruption | `TurnGate`; `ExternalUserTurnStartStrategy`; `ExternalUserTurnStopStrategy` |
| ASR | `KairosDeepgramSTTService` wrapping Pipecat `DeepgramSTTService` |
| Per-turn control | `DecisionProcessor`; `decide`; Sensei constitution, playbooks, readers, and contextual bandit |
| Memory retrieval | `MemoryStore` / `TurnMemory`; `PostgresRepository`; `BAAI/bge-small-en-v1.5` when `sentence-transformers` is available |
| Response model | Pipecat `OpenRouterLLMService`, configured by `KAIROS_MODEL_MAIN` |
| TTS | Pipecat `ElevenLabsTTSService`, `eleven_flash_v2_5`, sentence-boundary streaming |
| Persistence and telemetry | Postgres traces/signals through `Repository`; `TurnRecorder`; `SessionTimingTracker` |

## Sequence diagram

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant UI as Browser<br/>TalkButton + useKairosSession
    participant D as Daily WebRTC<br/>DailyCall / DailyTransport
    participant TG as TurnGate<br/>external turn strategies
    participant ASR as Deepgram ASR<br/>KairosDeepgramSTTService
    participant DP as DecisionProcessor
    participant MEM as MemoryStore<br/>PostgresRepository + in-process ranking
    participant DEC as Kairos decider<br/>readers + gate + bandit + playbook
    participant AGG as LLMContextAggregatorPair<br/>user aggregator
    participant LLM as OpenRouterLLMService<br/>KAIROS_MODEL_MAIN
    participant TTS as ElevenLabsTTSService<br/>eleven_flash_v2_5

    U->>UI: Press Talk
    UI->>D: setLocalAudio(true)
    UI->>D: app message kairos.ptt = down
    D->>TG: press()
    TG->>ASR: UserStartedSpeakingFrame
    TG-->>UI: kairos.state = listening

    loop Streaming speech
        U->>D: microphone audio
        D->>ASR: 16 kHz audio frames
        ASR-->>DP: InterimTranscriptionFrame
        opt At least 4 words and no speculation in flight
            DP->>MEM: load once if needed; for_turn(interim)
            MEM->>MEM: embed transcript; rank facts and traits
            MEM-->>DP: TurnMemory
            DP->>DEC: speculative decide(persist = false)
            DEC-->>DP: Decision + compiled system prompt
        end
    end

    U->>UI: Press Stop
    UI->>D: app message kairos.ptt = up
    Note over UI,D: Browser closes mic after 250 ms
    D->>TG: release()
    TG->>ASR: UserStoppedSpeakingFrame
    TG-->>UI: kairos.state = deciding
    ASR-->>DP: final TranscriptionFrame(s)
    Note over DP: Hold stop frame for 250 ms<br/>to collect late finals

    alt Final transcript materially matches speculation
        DP->>DP: Reuse speculative Decision
    else No speculation or transcript changed
        DP->>MEM: for_turn(final transcript)
        MEM-->>DP: TurnMemory
        DP->>DEC: decide(persist = false)
        DEC-->>DP: Decision + compiled system prompt
    end

    DP->>DP: Persist final trace and bind TurnRecorder
    DP->>LLM: LLMUpdateSettingsFrame(system instruction)
    DP->>TG: TurnSettledFrame(has_content = true)
    TG-->>UI: kairos.state = responding
    DP->>AGG: Release held UserStoppedSpeakingFrame
    AGG->>LLM: End turn with assembled context
    LLM-->>TTS: streamed response text
    TTS-->>D: 24 kHz audio
    D-->>UI: remote audio track
    TG-->>UI: kairos.state = speaking
    UI-->>U: Play response

    alt User presses Talk while Kairos speaks
        UI->>D: kairos.ptt = down
        D->>TG: press()
        TG->>TG: broadcast_interruption(); record barge_in
        TG-->>UI: kairos.state = listening
    else Response completes
        TG->>TG: record response_completed
        TG-->>UI: kairos.state = idle
    end
```

## Turn-decider state machine

The authoritative backend has no durable `thinking` or `interrupted` state.
`deciding` means the turn is settling and Kairos is selecting how to respond;
`responding` means an answer is expected but first audio has not arrived.
Interruption is a transition from `speaking` directly to `listening`, with a
`barge_in` signal recorded on the edge.

```mermaid
stateDiagram-v2
    [*] --> Offline
    Offline --> Connecting: connect() / POST sessions / Daily join
    Connecting --> Idle: joined; local mic disabled
    Connecting --> Error: session, permission, or Daily failure
    Error --> Connecting: user retries connect()

    Idle --> Listening: PTT down / mic open / TurnGate.press()
    Listening --> Deciding: PTT up / TurnGate.release()
    Deciding --> Responding: TurnSettledFrame(has_content = true)
    Deciding --> Idle: empty transcript or silent-turn watchdog
    Responding --> Speaking: BotStartedSpeakingFrame / first audio
    Responding --> Idle: first-audio watchdog expires
    Speaking --> Idle: BotStoppedSpeakingFrame
    Speaking --> Listening: PTT down / broadcast_interruption() / record barge_in
    Deciding --> Listening: PTT down / begin newer turn
    Responding --> Listening: PTT down / begin newer turn

    Idle --> Offline: disconnect or client leaves
    Listening --> Offline: disconnect or client leaves
    Deciding --> Offline: disconnect or client leaves
    Responding --> Offline: disconnect or client leaves
    Speaking --> Offline: disconnect or client leaves

    note right of Deciding
        DecisionProcessor may reuse speculation.
        Otherwise: memory retrieval,
        readers, gate, arm, playbook.
        The stop frame remains held.
    end note

    note right of Speaking
        "Interrupted" is an event,
        not a stored TurnState.
    end note
```

## Latency budget

The target column is the prototype acceptance goal. “Actual / estimated” is
limited to what the implementation currently measures; unsupported provider
estimates are intentionally not presented as observations.

| Step | Target | Actual / estimated | Notes |
| --- | ---: | ---: | --- |
| End-of-turn detection | <300 ms | 0 ms inferred detection; 250 ms configured settling | The user supplies the boundary with PTT. `DecisionProcessor` then waits 250 ms for late Deepgram finals. This meets the target only because endpoint ambiguity is delegated to the user. |
| Memory retrieval | <150 ms | Not instrumented | First use performs three sequential Postgres reads plus an embedding; later turns perform one embedding and in-process NumPy ranking. It runs on partial transcripts when speculation starts, but is sequential before `decide()`, not parallel with it. |
| LLM response start (TTFB) | <400 ms | Not instrumented | The main LLM cannot start until the decision prompt is installed. Speculation can hide readers during speech, but a miss can wait up to the 2,000 ms reader timeout. |
| TTS first audio | <200 ms | Not isolated | ElevenLabs starts on the first sentence. TTS provider latency is not measured separately from generation and transport. |
| Speech end → first audible response | <1,000 ms | Measured per turn; no baseline result committed | `SessionTimingTracker` records this end-to-end value and logs session p95. The current warning budget is 1,200 ms, plus 6,000 ms on the first turn, so configuration does not yet enforce this prototype target. |

