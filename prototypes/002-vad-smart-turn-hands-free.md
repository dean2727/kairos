---
prototype_id: "002"
title: "Hands-free VAD + smart-turn endpointing"
status: "proposed"
as_of: "2026-08-08"
source_commit: "a2e6dc9"
supersedes_interaction_model_of: "001"
interaction_model: "open mic, VAD plus smart-turn endpointing, with mute and barge-in"
transport: "Daily WebRTC (unchanged)"
orchestrator: "Pipecat PipelineWorker (unchanged)"
asr: "Deepgram nova-3-general (unchanged)"
response_model: "OpenRouter model selected by KAIROS_MODEL_MAIN (unchanged)"
tts: "ElevenLabs eleven_flash_v2_5 (unchanged)"
memory: "Postgres + pgvector, session-cached MemoryStore (unchanged)"
---

# Prototype 002: Hands-free VAD + smart-turn endpointing

Prototype 001 delegates the hardest question in voice interaction — *is this
person finished, or thinking?* — to the user, via a talk toggle. That was the
right trade while the decision and memory layers were the things under test:
deterministic boundaries meant any latency or misfire belonged to Kairos, not to
endpointing. It is not a conversation.

This prototype removes the toggle. Silero VAD detects speech, the Smart Turn v3
model decides whether an utterance is complete, and a configurable fallback
window covers the case where the model says "incomplete" but the silence keeps
going. Everything that makes Kairos *Kairos* is preserved unchanged: the readers
still fire speculatively during speech, the constitution gate still runs, the
bandit still draws an arm, and generation still cannot begin until the winning
playbook has been installed as the system instruction.

The one structural change is *where* that last guarantee is enforced. See
[Turn-boundary ownership](#turn-boundary-ownership-the-one-real-design-decision).

Scope note: this prototype keeps the Deepgram → OpenRouter → ElevenLabs cascade.
Replacing it with a speech-to-speech realtime service is a separate prototype,
and it is deliberately sequenced after this one so that the turn-taking change
and the model change can be judged independently.

## What changes relative to 001

| Concern | 001 | 002 |
| --- | --- | --- |
| Turn start | `kairos.ptt: down` app message | Silero VAD, with a transcription fallback |
| Turn end | `kairos.ptt: up` app message | Smart Turn v3 prediction, or fallback silence window |
| Microphone | Closed except during a turn | Open for the session, with an explicit mute |
| Barge-in trigger | Button press during bot speech | User speech during bot speech, word-gated |
| Decision gate | Hold `UserStoppedSpeakingFrame` before the aggregator | Hold the context/run frame after the aggregator |
| Speculative reads | Deepgram interims, ≥4 words | Unchanged |
| Decision layer, memory, tape | — | Unchanged |

## HCI requirements mapped to technical decisions

| User need, ambiguity, or failure mode | Proposed technical decision | Consequence / risk to evaluate |
| --- | --- | --- |
| Operating a control is not conversation; the user should just talk. | `SileroVADAnalyzer` on `LLMUserAggregatorParams`, `VADUserTurnStartStrategy` plus `TranscriptionUserTurnStartStrategy` as fallback for soft speech. | Hands-free. Endpointing ambiguity moves from the user back to the system, which is the whole risk surface of this prototype. |
| A pause to gather a thought must not be read as the end of a turn. | `TurnAnalyzerUserTurnStopStrategy` with `LocalSmartTurnAnalyzerV3`: an ML model judges completion from intonation and linguistic cues, not silence alone. | This is the core bet. Failure mode is Kairos answering a half-finished thought, which is exactly the interruption the constitution is meant to avoid. |
| When the model is unsure, the system still has to do something. | Smart Turn falls back to completing the turn after `SmartTurnParams.stop_secs` of continued silence. Exposed as `KAIROS_SMART_TURN_STOP_SECS`. | This is the tunable patience dial. Too low cuts people off; too high makes Kairos feel slow and unsure. |
| Patience is person-specific: some people pause mid-sentence constantly. | Not learned in this prototype. Instead, log the evidence needed to learn it later: which mechanism ended each turn, how long the fallback waited, and whether the user resumed immediately afterwards. | Avoids fitting a per-user parameter on noise. Personalization becomes a later change with data behind it. |
| An open mic is a real privacy change from 001, where Kairos heard nothing until invited. | The talk button becomes a mute toggle; muted is a visible, persistent state, not a momentary one. Local audio is genuinely disabled, not merely ignored server-side. | Honest privacy story, but the default posture inverts. The UI must make "I am hearing you" unmistakable. |
| Backchannels ("mhmm", "yeah", "right") should not interrupt Kairos mid-sentence. | `MinWordsUserTurnStartStrategy(min_words=…)` as the interruption gate: the word threshold applies only while the bot is speaking, so a single word still starts a turn when the bot is silent. | Without this, every backchannel becomes a false `barge_in` signal — and `barge_in` is a friction signal the bandit learns from, so the damage is to learning, not just UX. |
| A user must still be able to stop an unwanted or overly long response. | Interruption is emitted by the start strategy when the word gate is passed; `TurnGate` keeps recording `barge_in` with milliseconds into the response. | Barge-in stays measurable. Its meaning shifts from "deliberate press" to "started talking over it", which changes what the signal is evidence *of*. |
| The response strategy must still be chosen before generation begins. | The hold moves downstream of the aggregator: the decision layer holds the frame that triggers inference, installs the system instruction, then releases it. | Preserves the 001 guarantee under a turn model the aggregator now owns. Verification of the exact frame to hold is the main implementation risk. |
| Endpointing must not eat the latency budget that speculation was built to protect. | Readers keep firing on Deepgram interims during speech. Turn-end only reconciles the final transcript, finishes retrieval, draws the arm, and injects. | If speculation is discarded (transcript moved materially), the reader timeout lands on the speech path exactly as in 001 — but now with VAD and smart-turn latency stacked in front of it. |
| Feedback must stay honest now that the user no longer knows when their turn ended. | The existing `idle`/`listening`/`deciding`/`responding`/`speaking` states remain, but `listening` is now agent-authoritative rather than driven by a local button press. | The UI stops predicting its own state. A visible transition into `deciding` is now the only cue that Kairos believes you are finished. |
| Prosody features assume a real speech boundary. | `SessionTimingTracker.open_turn()` moves to VAD speech start, `close_turn()` to turn end. | Improvement, not just a port: `response_latency_ms` currently measures *time until the user pressed a button*. Under VAD it measures time until they actually started speaking, which is what the feature was always supposed to mean. |
| Existing per-user baselines were measured under push-to-talk. | Treat 002 as a fresh baseline regime: reset the tape between prototypes rather than pooling. | Pooling would mix two different measurement definitions of the same signal into one z-score. |

## Turn-boundary ownership: the one real design decision

In Pipecat 1.x the user turn stop strategy lives on the aggregator, and when it
triggers, the aggregator both emits `UserStoppedSpeakingFrame` *and* pushes the
aggregated user message into the LLM context. That is the step which starts
inference.

Prototype 001's guarantee works because `TurnGate` synthesizes the turn frames
from push-to-talk edges, so `DecisionProcessor` — sitting upstream of the
aggregator — can hold `UserStoppedSpeakingFrame` until the playbook is
installed. Once the aggregator owns turn detection, there is no upstream stop
frame left to hold. The hold has to move.

Three ways to keep "decide before generate":

| Option | Mechanism | Assessment |
| --- | --- | --- |
| A. Keep external strategies; teach `TurnGate` to run VAD and smart turn itself | `TurnGate` keeps synthesizing the turn frames, so nothing downstream changes | Smallest downstream diff, but reimplements audio buffering, transcript waiting, and the STT-latency fallback that `TurnAnalyzerUserTurnStopStrategy` already provides. Rejected as the default: it rebuilds tested library behavior. |
| B. Adopt the built-in strategies; move the decision gate downstream of the aggregator | `DecisionProcessor` sits between the aggregator and the LLM, holds the frame that triggers inference, pushes `LLMUpdateSettingsFrame`, then releases | **Recommended.** Uses the library's tested endpointing. Transcription frames still reach it for speculative reads, since the aggregator forwards them. |
| C. Deferred detector plus external completion | Wrap the smart-turn strategy in `deferred(...)` so it drives inference without finalizing, and finalize with `ExternalUserTurnCompletionStopStrategy` once Kairos emits the completion frame | Most idiomatic: the library explicitly supports an external component deciding when a turn is complete. Prefer this if the public API confirms it, since it makes "the decision layer finalizes the turn" a first-class contract rather than a held frame. |

Plan: implement B, and switch to C during implementation if the completion-frame
API is public and behaves as documented. Both preserve the same invariant, and
the invariant — not the mechanism — is what the acceptance check tests.

## Sequence diagram

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as Browser (mute control, useKairosSession)
    participant D as Daily WebRTC
    participant TG as TurnGate (state, barge-in, notifications)
    participant ASR as Deepgram ASR (KairosDeepgramSTTService)
    participant AGG as User aggregator (VAD, smart turn, context)
    participant DP as DecisionProcessor (speculation and gate)
    participant MEM as MemoryStore
    participant DEC as Kairos decider (readers, gate, bandit, playbook)
    participant LLM as OpenRouterLLMService
    participant TTS as ElevenLabsTTSService

    Note over UI,D: Mic is open for the session unless muted

    U->>D: starts speaking
    D->>AGG: audio frames
    AGG->>AGG: Silero VAD detects speech onset
    AGG-->>TG: UserStartedSpeakingFrame
    TG-->>UI: kairos.state = listening

    loop Streaming speech
        D->>ASR: audio frames
        ASR-->>DP: InterimTranscriptionFrame
        opt At least 4 words and no speculation in flight
            DP->>MEM: load once if needed, then for_turn(interim)
            MEM-->>DP: TurnMemory
            DP->>DEC: speculative decide(persist = false)
            DEC-->>DP: Decision and compiled system prompt
        end
    end

    U->>D: pauses
    AGG->>AGG: VAD reports silence after stop_secs
    AGG->>AGG: Smart Turn v3 classifies the utterance

    alt Turn classified complete
        AGG->>AGG: finalize turn
    else Classified incomplete
        AGG->>AGG: keep waiting, finalize only if silence exceeds SmartTurnParams.stop_secs
    end

    ASR-->>DP: final TranscriptionFrame(s)
    AGG-->>TG: UserStoppedSpeakingFrame
    TG-->>UI: kairos.state = deciding
    AGG->>DP: context frame that would trigger inference
    Note over DP: Hold it, generation must not start yet

    alt Final transcript materially matches speculation
        DP->>DP: Reuse speculative Decision
    else No speculation or transcript changed
        DP->>MEM: for_turn(final transcript)
        MEM-->>DP: TurnMemory
        DP->>DEC: decide(persist = false)
        DEC-->>DP: Decision and compiled system prompt
    end

    DP->>DP: Persist trace and record the endpoint_decision signal
    DP->>LLM: LLMUpdateSettingsFrame(system instruction)
    DP->>TG: TurnSettledFrame(has_content = true)
    TG-->>UI: kairos.state = responding
    DP->>LLM: Release held context frame
    LLM-->>TTS: streamed response text
    TTS-->>D: 24 kHz audio
    TG-->>UI: kairos.state = speaking
    D-->>UI: remote audio track
    UI-->>U: Play response

    alt User talks over Kairos and passes the word gate
        AGG->>AGG: start strategy emits interruption
        AGG-->>TG: UserStartedSpeakingFrame
        TG->>TG: broadcast_interruption() and record barge_in
        TG-->>UI: kairos.state = listening
    else User backchannels below the word gate
        AGG->>AGG: no turn start and no interruption
        Note over TG: No barge_in signal is recorded
    else Response completes
        TG->>TG: record response_completed
        TG-->>UI: kairos.state = idle
    end
```

## Turn-decider state machine

The five conversational states are unchanged. What changes is who causes the
transitions: every edge that used to read "PTT down" or "PTT up" is now produced
by VAD and the turn analyzer, and `Muted` is added as a deliberate, visible
state rather than the implicit resting posture of 001.

```mermaid
stateDiagram-v2
    [*] --> Offline
    Offline --> Connecting: connect() / POST sessions / Daily join
    Connecting --> Idle: joined; mic live
    Connecting --> Error: session, permission, or Daily failure
    Error --> Connecting: user retries connect()

    Idle --> Muted: user mutes / setLocalAudio(false)
    Muted --> Idle: user unmutes

    Idle --> Listening: VAD speech onset
    Listening --> Idle: speech ended with no transcript
    Listening --> Deciding: smart turn complete, or fallback stop_secs elapsed
    Deciding --> Responding: TurnSettledFrame(has_content = true)
    Deciding --> Idle: empty transcript or silent-turn watchdog
    Responding --> Speaking: BotStartedSpeakingFrame / first audio
    Responding --> Idle: first-audio watchdog expires
    Speaking --> Idle: BotStoppedSpeakingFrame
    Speaking --> Listening: user speech passes the word gate / record barge_in
    Deciding --> Listening: user resumes speaking / begin newer turn
    Responding --> Listening: user resumes speaking / begin newer turn

    Idle --> Offline: disconnect or client leaves
    Listening --> Offline: disconnect or client leaves
    Deciding --> Offline: disconnect or client leaves
    Responding --> Offline: disconnect or client leaves
    Speaking --> Offline: disconnect or client leaves

    note right of Listening
        Smart Turn may classify incomplete.
        The turn stays open through the pause.
        Speculative reads continue.
    end note

    note right of Deciding
        The inference trigger is held here.
        Reuse speculation, or re-read,
        then install the playbook.
    end note
```

## The three timers, and which one is the dial

The most common way to get this wrong is to tune the wrong silence value. There
are three, and they do different jobs.

| Timer | Job | Default | Tune it? |
| --- | --- | ---: | --- |
| `VADParams.stop_secs` | Low-level "the audio went quiet" threshold feeding the turn analyzer | 0.2 s | No. Smart Turn v3 is trained against short VAD windows, and changing it invalidates the built-in STT p99 fallback timings. |
| `SmartTurnParams.stop_secs` | How long to keep waiting after the model says *incomplete* before ending the turn anyway | Model default | **Yes. This is the patience dial**, exposed as `KAIROS_SMART_TURN_STOP_SECS`. |
| `KAIROS_TURN_STOP_AGGREGATION_MS` | How long `DecisionProcessor` collects late Deepgram finals before settling | 250 ms | Keep. Orthogonal to endpointing; it protects the transcript, not the boundary. |

A fourth value, the aggregator's `user_turn_stop_timeout` (default 5 s), is a
backstop for a turn that never finalizes at all, not part of normal timing.

## Toward learnable patience

Personalizing the fallback window is attractive and premature. Smart Turn v3
already does the hard part from audio; a per-user parameter fitted on a handful
of turns will mostly fit noise. This prototype therefore ships one configurable
value and instruments the evidence a later prototype would need.

New signal, written per turn alongside the existing detectors:

- `endpoint_decision` — how the turn ended (`model` or `fallback`), how long the
  fallback waited, and how long the trailing silence was.

New derived signal, written when it occurs:

- `user_resumed_after_close` — the user started speaking again within a short
  window after their turn was closed and before Kairos produced audio. This is
  the cleanest available evidence of a premature cut, and it is distinct from
  `barge_in`, which is evidence about the *response*, not the boundary.

Existing signals that become boundary evidence once `endpoint_decision` is
joined to them: `barge_in` (cut off too early, or the answer was unwanted),
`rephrase` (the answer addressed half a thought), `response_completed`.

Only after these accumulate does a per-user patience parameter become a bandit-
shaped problem rather than a guess.

## Configuration

New environment variables, all with defaults, following the existing
`AgentSettings` pattern. These are added to `.env.example` in the same change
that implements them, not in this document.

| Variable | Purpose | Proposed default |
| --- | --- | --- |
| `KAIROS_TURN_MODE` | `push_to_talk` or `smart_turn`; keeps 001 runnable as the control condition | `smart_turn` |
| `KAIROS_VAD_STOP_SECS` | Silero silence threshold; exposed for experiments, expected to stay put | 0.2 |
| `KAIROS_VAD_CONFIDENCE` | Silero speech-probability threshold | Library default |
| `KAIROS_SMART_TURN_STOP_SECS` | Fallback patience after an incomplete classification | Library default |
| `KAIROS_SMART_TURN_PRE_SPEECH_MS` | Audio retained before detected speech onset | Library default |
| `KAIROS_SMART_TURN_MAX_DURATION_SECS` | Rolling-window cap for long utterances | Library default |
| `KAIROS_INTERRUPT_MIN_WORDS` | Words required to interrupt while the bot is speaking | 3 |
| `KAIROS_USER_TURN_STOP_TIMEOUT_S` | Aggregator backstop for a turn that never finalizes | 5.0 |
| `KAIROS_RESUME_AFTER_CLOSE_MS` | Window in which resumed speech counts as a premature cut | 1500 |

Deprecated by this prototype when `KAIROS_TURN_MODE=smart_turn`: the
`kairos.ptt` app message and the browser's `MIC_CLOSE_DELAY_MS` tail, both of
which exist only to protect an explicitly closed mic.

## Components

| Concern | Change |
| --- | --- |
| `_user_aggregator_params` | Replace `ExternalUserTurnStartStrategy` / `ExternalUserTurnStopStrategy` and `vad_analyzer=None` with `SileroVADAnalyzer`, VAD plus transcription start strategies, `MinWordsUserTurnStartStrategy` as the interruption gate, and `TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3(...))` |
| `DecisionProcessor` | Moves downstream of the aggregator; holds the inference-triggering frame instead of `UserStoppedSpeakingFrame`. Speculation, reuse, memory retrieval, and trace writing are unchanged |
| `TurnGate` | Stops synthesizing turn frames and stops handling press/release. Retains bot-speaking tracking, barge-in recording, first-audio timing, watchdogs, and client notifications |
| `SessionTimingTracker` | `open_turn()` / `close_turn()` driven by VAD onset and turn end rather than button edges |
| `TurnRecorder` | Adds `on_endpoint_decision` and `on_user_resumed_after_close` |
| `pipeline.py` | Drops the `on_app_message` push-to-talk handler in smart-turn mode; branches pipeline construction on `KAIROS_TURN_MODE` |
| `AgentSettings` | Adds the variables above |
| `useKairosSession` | Mic stays live after join; talk toggle becomes mute; `kairos.ptt` and the mic-close timer removed |
| `turn-machine.ts` | Drops `talk-start` / `talk-end`; the agent becomes the sole authority on conversational phase; adds a muted phase |
| `TalkButton`, `Orb`, `phaseLabel` | Relabelled for a hands-free session; the control communicates mute, not turn-taking |
| `verify_agent.py` | Extends to cover the new invariants below |
| Migration | One migration for the new signal detectors, if the schema constrains detector names |

## Latency budget

Targets carry over from 001 so the two prototypes can be compared on the same
axis. Push-to-talk met the endpointing target only by delegating the problem to
the user; 002 takes that cost back, and the honest expectation is that
end-of-turn detection stops being free.

| Step | Target | Expected under 002 | Notes |
| --- | ---: | ---: | --- |
| End-of-turn detection | <300 ms | 200 ms VAD silence, plus smart-turn inference, plus transcript wait | Documented as sub-100 ms CPU inference for Smart Turn v3. The transcript wait is usually the largest and most variable term, and it is the STT provider's latency, not ours. To be measured, not assumed. |
| Fallback path (incomplete classification) | n/a | `KAIROS_SMART_TURN_STOP_SECS` on top of the above | Deliberate patience, not a regression. Must be reported separately or it will contaminate the p95. |
| Memory retrieval | <150 ms | Unchanged from 001; still not instrumented | Should be instrumented in this prototype, since endpointing latency now competes for the same budget. |
| LLM response start (TTFB) | <400 ms | Unchanged | Still cannot start before the playbook is installed; a discarded speculation still risks the 2,000 ms reader timeout. |
| TTS first audio | <200 ms | Unchanged | ElevenLabs starts on the first sentence. |
| Speech end → first audible response | <1,000 ms | Measured per turn; expected to rise versus 001 | `SessionTimingTracker` already records this and logs session p95. Speech end now means a detected boundary rather than a button release, so the number is comparable in units but not in provenance. |

## Acceptance criteria

Invariants, stated so they hold under option B or C:

1. Generation never begins before the winning playbook is installed. In a run
   where the decision layer is deliberately slowed, no response text is produced
   until the settings delta has been pushed.
2. A decision failure still yields an answer, on the previous system
   instruction, exactly as in 001.
3. A mid-utterance pause longer than `VADParams.stop_secs` but classified
   incomplete does not end the turn, and the accumulated transcript covers the
   whole utterance rather than the fragment before the pause.
4. Speculative reads still fire during speech and are still reused when the
   final transcript has not moved materially. The reuse-versus-cold-read gap
   from `verify_agent.py` remains visible.
5. A single-word backchannel while the bot is speaking produces no interruption
   and no `barge_in` signal; speech above the word gate produces both.
6. Every turn writes exactly one trace row and one `endpoint_decision` signal.
7. A turn that transcribes to nothing releases the UI to idle without writing a
   trace row.
8. Muting genuinely stops audio at the browser, and Kairos produces no turn
   while muted.

## Open questions to resolve during implementation

These are library-behavior questions to confirm against the pinned Pipecat
version rather than assume:

- Which frame the aggregator emits to trigger inference, and whether holding it
  downstream cleanly defers generation.
- Whether `InterimTranscriptionFrame` and `TranscriptionFrame` are forwarded
  past the aggregator, which option B depends on for speculative reads.
- Whether the deferred-detector plus external-completion API of option C is
  public and behaves as documented; if so, prefer it.
- Whether `UserStoppedSpeakingFrame` reaches `TurnGate` upstream, which
  determines whether the client-facing `deciding` notification stays in
  `TurnGate` or moves to the decision layer.
- Whether Deepgram finalization short-circuits the strategy's STT wait, which
  would materially reduce end-of-turn latency.
- Whether `LocalSmartTurnAnalyzerV3` inference is fast enough on the deployed
  container to stay off the critical path, and whether it needs its own budget
  warning like `KAIROS_FIRST_AUDIO_BUDGET_MS`.

## Deliberately out of scope

- Speech-to-speech realtime models. Keeping the cascade means 001 remains a
  valid control for judging whether hands-free endpointing alone changed the
  conversation. A realtime service belongs in a later prototype, where the same
  local-turn-ownership argument applies with server-side turn detection
  disabled.
- Full-duplex behavior — backchannels from Kairos, speaking and listening at
  once. That requires a settled-utterance boundary that is semantic rather than
  acoustic, and the per-turn trace model would need rethinking first.
- Per-user learned patience. Instrumented here, learned later.
- Acoustic prosody beyond timing. Still needs raw-audio analysis, unchanged
  from the 001 scope note.
