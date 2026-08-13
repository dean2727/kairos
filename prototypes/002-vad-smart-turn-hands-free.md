---
prototype_id: "002"
title: "Hands-free VAD + smart-turn endpointing, with silence as a move"
status: "proposed"
as_of: "2026-08-13"
source_commit: "d672112"
supersedes_interaction_model_of: "001"
interaction_model: "open mic, VAD plus smart-turn endpointing, silence is a decision, mute and barge-in"
transport: "Daily WebRTC (unchanged)"
orchestrator: "Pipecat PipelineWorker (unchanged)"
asr: "Deepgram nova-3-general (unchanged)"
response_model: "OpenRouter model selected by MODEL_MAIN (unchanged)"
tts: "ElevenLabs eleven_flash_v2_5 (unchanged)"
memory: "Postgres + pgvector, session-cached MemoryStore (unchanged)"
arms: "6 speech arms unchanged, plus hold_silence, give_space, prompt_gently"
---

# Prototype 002: Hands-free endpointing, with silence as a move

Prototype 001 delegates the hardest question in voice interaction — *is this
person finished, or thinking?* — to the user, via a talk toggle. That was the
right trade while the decision and memory layers were the things under test:
deterministic boundaries meant any latency or misfire belonged to Kairos, not to
endpointing. It is not a conversation.

This prototype removes the toggle. Silero VAD detects speech and the Smart Turn
v3 model judges whether an utterance is complete, from intonation and linguistic
cues rather than silence length. Three things follow from that change, and all
three are the substance of this prototype:

1. **The system now hears how you sound, not just what you said.** Smart Turn is
   an acoustic model running on raw audio in-process. Its judgment, and the
   cheap acoustic measurements available alongside it, become features the
   bandit can select on. This partially pulls forward what MVP-PLAN N4(d)
   deferred as post-MVP.
2. **Guessing ahead has to happen repeatedly.** One speculative read fired four
   words into a hands-free turn is stale by the time that turn ends. Reads
   re-fire at every natural pause; the arm is still drawn exactly once.
3. **Silence becomes a decision rather than a timeout.** No single silence
   threshold can both give someone thirty seconds to think and answer someone
   who is plainly finished. So prolonged silence stops being a timer and becomes
   a decision point with its own arms — including the option to say nothing at
   all, which the current six arms cannot express.

Scope note: this prototype keeps the Deepgram → OpenRouter → ElevenLabs cascade.
Replacing it with a speech-to-speech realtime service is a separate prototype,
deliberately sequenced after this one so the turn-taking change and the model
change can be judged independently.

## What changes relative to 001

| Concern | 001 | 002 |
| --- | --- | --- |
| Turn start | `kairos.ptt: down` app message | Silero VAD, with a transcription fallback |
| Turn end | `kairos.ptt: up` app message | Smart Turn v3 prediction, or the silence ceiling |
| Microphone | Closed except during a turn | Open for the session, with an explicit mute |
| Barge-in trigger | Button press during bot speech | User speech during bot speech, word-gated |
| Decision gate | Hold `UserStoppedSpeakingFrame` before the aggregator | Hold the context/run frame after the aggregator |
| Speculative reads | Once per turn, at 4 words | Once per natural pause, capped |
| Decision points per turn | One | One per silence checkpoint, plus one at the boundary |
| Arms | 6, all of which speak | 9; three of them govern silence, one of which stays silent |
| Prosody features | Deepgram word timings only | Word timings plus loudness, voicing, and the turn model's own confidence |
| Memory, constitution, bandit, tape | — | Unchanged in kind |

## HCI requirements mapped to technical decisions

| User need, ambiguity, or failure mode | Proposed technical decision | Consequence / risk to evaluate |
| --- | --- | --- |
| Operating a control is not conversation; the user should just talk. | `SileroVADAnalyzer` on `LLMUserAggregatorParams`, `VADUserTurnStartStrategy` plus `TranscriptionUserTurnStartStrategy` as fallback for soft speech. | Hands-free. Endpointing ambiguity moves from the user back to the system, which is the whole risk surface of this prototype. |
| A pause to gather a thought must not be read as the end of a turn. | `TurnAnalyzerUserTurnStopStrategy` with `LocalSmartTurnAnalyzerV3`: an ML model judges completion from intonation and linguistic cues, not silence alone. | The core bet. Failure mode is Kairos answering a half-finished thought, which is exactly the interruption the constitution exists to prevent. |
| Someone who needs 30 seconds to think must get 30 seconds; someone who is plainly done must not wait. | Neither case is handled by a threshold. Prolonged silence enters the decision layer as a checkpoint with silence-specific arms, re-deciding on a backoff schedule. | The central design change of this prototype. Costs a decision cycle per checkpoint and new corpus entries. |
| Sometimes the right move is to say nothing at all. | New arm `hold_silence`, which short-circuits: no system-instruction injection, no OpenRouter call, no TTS. The pipeline loop closes and the client is told it is being given room. | Makes not-speaking a first-class learnable move. Breaks the tape's assumption that every decision yields a response, which the trace and rubric layers must absorb. |
| A person who has stalled and feels watched needs different help than a person who is mid-thought. | Two speaking silence arms: `give_space` (a brief line that hands the floor back) and `prompt_gently` (one open question). | Both are interruptions of thinking if mis-timed, which is precisely why they are bandit-selected per user rather than rule-triggered. |
| How a person sounds carries intent that their words do not. | New `AcousticTracker` reading `InputAudioRawFrame`, plus the turn model's own completion probability, feeding the existing idiographic feature machinery. | Free signal: we already pay for the audio and the inference. Adds CPU on the speech path and, for pitch, a new dependency. |
| A guess made four words in is worthless by the end of a rambling turn. | Speculative reads re-fire at every pause the analyzer classifies incomplete, bounded by a per-turn cap and a minimum word delta. | Keeps the reuse trick working under long turns. Each read costs `READER_SAMPLES` paraphrases plus a stakes call, so the cap is a real budget, not a formality. |
| An open mic is a genuine privacy change from 001, where Kairos heard nothing until invited. | The talk button becomes a mute toggle; muted is a visible, persistent state. Local audio is genuinely disabled, not merely ignored server-side. | Honest privacy story, but the default posture inverts. The UI must make "I am hearing you" unmistakable. |
| Backchannels should not interrupt Kairos mid-sentence. | `MinWordsUserTurnStartStrategy` as the interruption gate: the word threshold applies only while the bot is speaking, so one word still starts a turn when the bot is silent. | Without this every "mhmm" becomes a false `barge_in` — and `barge_in` is a friction signal the bandit learns from, so the damage is to learning, not just to UX. |
| The response strategy must still be chosen before generation begins. | The hold moves downstream of the aggregator: the decision layer holds the frame that triggers inference, installs the system instruction, then releases it. | Preserves the 001 guarantee under a turn model the aggregator now owns. |
| Feedback must stay honest now that the user no longer knows when their turn ended. | Existing states remain and one is added: `holding`, rendered as "giving you space to think". | Silence from Kairos is now ambiguous between thinking, holding, and being broken. The UI has to disambiguate or the feature reads as a hang. |
| Prosody features assume a real speech boundary. | `SessionTimingTracker.open_turn()` moves to VAD speech onset, `close_turn()` to turn end. | Improvement, not just a port: `response_latency_ms` currently measures time until a button press. Under VAD it measures time until speech actually began, which is what the feature always meant. |
| Existing per-user baselines were measured under push-to-talk. | Treat 002 as a fresh baseline regime; reset the tape between prototypes rather than pooling. | Pooling would mix two different measurement definitions of the same signal into one z-score. |

## Turn-boundary ownership

In Pipecat 1.x the user turn stop strategy lives on the aggregator, and when it
triggers, the aggregator both emits `UserStoppedSpeakingFrame` *and* pushes the
aggregated user message into the LLM context. That push is what starts inference.

Prototype 001's guarantee works because `TurnGate` synthesizes the turn frames
from push-to-talk edges, so `DecisionProcessor` — upstream of the aggregator —
can hold `UserStoppedSpeakingFrame` until the playbook is installed. Once the
aggregator owns turn detection, there is no upstream stop frame left to hold.

| Option | Mechanism | Assessment |
| --- | --- | --- |
| A. Keep external strategies; teach `TurnGate` to run VAD and smart turn itself | `TurnGate` keeps synthesizing turn frames, so nothing downstream changes | Smallest downstream diff, but reimplements audio buffering, transcript waiting, and the STT-latency fallback the library already provides. Rejected as default. |
| B. Adopt the built-in strategies; move the decision gate downstream of the aggregator | `DecisionProcessor` sits between the aggregator and the LLM, holds the inference-triggering frame, pushes `LLMUpdateSettingsFrame`, then releases | **Recommended.** Uses the library's tested endpointing. Transcription frames still reach it for speculative reads, since the aggregator forwards them. |
| C. Deferred detector plus external completion | Wrap the smart-turn strategy in `deferred(...)` so it drives inference without finalizing, and finalize with `ExternalUserTurnCompletionStopStrategy` once Kairos emits the completion frame | Most idiomatic: the library explicitly supports an external component deciding when a turn is complete. Prefer if the public API confirms it. |

Plan: implement B, switch to C during implementation if the completion-frame API
is public and behaves as documented. Both preserve the same invariant, and the
invariant is what the acceptance check tests.

## Two decision points per turn

The single most important structural change. A turn now has two kinds of
decision moments, with different arm sets and different costs.

| | Utterance boundary | Silence checkpoint |
| --- | --- | --- |
| Fires when | The analyzer classifies the utterance complete, or the silence ceiling is reached | Silence passes a checkpoint while the analyzer still says incomplete |
| How often | Exactly once per turn | Zero or more times, on a backoff schedule |
| Feasible arms | The six speech arms, gated by the constitution as today | `hold_silence`, `give_space`, `prompt_gently` |
| Always-feasible fallback | `admit_ignorance` (constitution rule 4) | `hold_silence` |
| Ends the turn | Yes | No. `hold_silence` re-arms; the other two speak and then keep listening |
| Transcript | Final, complete | Partial, still growing |
| Trace row | One, `decision_kind = utterance` | One per checkpoint, `decision_kind = silence_checkpoint` |

Both go through the same machinery — readers, calibration, constitution gate,
Thompson draw, playbook compile — because a silence checkpoint is a judgment
about a person under uncertainty, which is the thing this system exists to make.
What differs is the feasible set and whether the outcome produces speech.

One spoken utterance can therefore produce several trace rows: N checkpoint rows
plus one boundary row. That is a deliberate departure from "one row per thing
said", and `decision_kind` is what keeps the tape honest about it.

## Silence as a move

### The arms

| Arm | What it does | Path |
| --- | --- | --- |
| `hold_silence` | Nothing audible. Keeps the turn open and re-arms the next checkpoint. | **Short-circuits.** No system-instruction injection, no OpenRouter call, no TTS. The trace row is written, the client is notified, the loop closes. |
| `give_space` | One brief line that hands the floor back, e.g. acknowledging they are thinking. | Normal path, with the playbook constraining it to a single short line and a tight token cap. |
| `prompt_gently` | One open question aimed at a stall that reads as stuck rather than thinking. | Normal path. Closest in character to `socratic`, but scoped to an unfinished turn. |

`hold_silence` is the default and the safe fallback: staying quiet is the one
move that cannot violate the constitution the way speech can, which is what lets
it play the role `admit_ignorance` plays at an utterance boundary — the arm that
guarantees the feasible set is never empty.

The two speaking arms are genuinely costly when mistimed: interrupting someone
mid-thought to tell them to take their time is worse than silence. That cost is
exactly why they are drawn rather than rule-triggered, and why their rubrics
have to grade timing, not just wording.

### The cadence

Checkpoints back off geometrically: frequent early, when the person is most
likely to have simply finished ambiguously, and rare later, when they are
plainly deep in thought and the useful thing is to leave them alone.

With the proposed defaults, checkpoints land at roughly 1.5 s, 4.2 s, 9.1 s,
17.8 s and 33.6 s, and then the ceiling ends the pause. Five decisions cover a
forty-five second silence. Someone who needs thirty seconds gets it, because
each checkpoint keeps drawing `hold_silence` — and the bandit learns, per user,
how long that person actually needs. That is the learnable-patience idea from
the earlier draft, expressed as arms under the constitution instead of a scalar
somebody has to tune.

### What the client sees

`hold_silence` needs its own visible state or it is indistinguishable from a
hang. A new `TurnState` value, `holding`, is published and rendered as
"giving you space to think". It is a resting state, not a progress state: the
orb should read as attentive and patient rather than as work in progress.

### Consequences to absorb

- **The tape assumes a response.** `ResponseRecorder` attaches response text to
  the trace row; a `hold_silence` row has none. Its outcome is what the person
  does next, which makes the new `silence_resumed` and `silence_abandoned`
  signals the reward channel rather than an optional extra.
- **The rubrics grade utterances.** `sensei/rubrics/hold_silence.md` has to grade
  a decision with no text in it, using what followed. This is a genuine
  difference in kind from the six existing rubrics and it lands on the night
  shift (N14/N15), which is why credit assignment for silence arms is called out
  as a dependency rather than assumed to work.
- **Passivity risk.** A bandit that discovers silence is cheap and safe could
  drift toward never speaking. Exploration floors on the two speaking arms
  matter more here than elsewhere.
- **The analyzer degrades during long silence.** With `max_duration_secs` at
  8 s, a rolling window means that thirty seconds into a pause the model is
  scoring mostly silence. Its confidence should carry decaying reliability as
  the pause extends, and the decision layer, not the model, should own the late
  checkpoints.

## What the readers can now hear

Smart Turn v3 is a raw-audio model computing Whisper-style log-mel features and
judging completion from intonation. Running it and reading only its boolean is
paying for acoustic analysis and discarding the result. Everything below feeds
the existing machinery unchanged: idiographic z-scores against this user's own
baselines, `(value, reliability)` pairs, and absent rather than zero when
unmeasured.

**Tier 1 — numpy only, no new dependencies, cheap enough for the speech path:**

| Feature | Source | Why it should matter to arm selection |
| --- | --- | --- |
| `turn_completion_confidence` | Smart Turn probability at the boundary | Low confidence means the turn ended on a ceiling, not a judgment — evidence the person may not be finished |
| `completion_confidence_trend` | The same probability across the turn's pauses | Rising across pauses means converging on done; flat and low means a habitual trailer-off |
| `incomplete_pause_count` | Count of pauses classified incomplete | The signature of thinking aloud, distinct in character from `filler_rate` |
| `longest_mid_turn_pause_ms` | Silero pause durations | Separates one long hesitation from many short ones |
| `loudness_mean_dbfs`, `loudness_variance` | RMS per audio frame | Volume, requested directly; variance separates flat delivery from animated |
| `terminal_loudness_slope` | Energy over the final ~1 s of speech | Trailing off versus landing firmly — the cheapest available "did they actually finish" cue |
| `voiced_ratio` | Silero per-frame speech probability | Speech versus silence within the turn |
| `vad_confidence_mean` | Silero probability while speaking | Proxy for mumbling, distance from the mic, or hesitant delivery |

**Tier 2 — needs a pitch tracker dependency and more CPU:**

| Feature | Why |
| --- | --- |
| `pitch_mean_hz`, `pitch_variance` | Baseline pitch and expressiveness, idiographic |
| `terminal_pitch_slope` | Rising terminal pitch reads as a question or a continuation, falling as a completed declarative. The single most informative turn-final prosodic cue, and the natural complement to `terminal_loudness_slope` |

**Tier 3 — only if the library exposes it:** the model's internal log-mel
embedding as a dense feature. Listed for completeness; skip unless the public
API surfaces it, since reaching into ONNX internals is not worth the coupling.

Implementation notes. A new `AcousticTracker` processor taps
`InputAudioRawFrame` next to `SessionTimingTracker`, which keeps word-timing and
waveform measurement in separate, separately-testable places. RMS and VAD
statistics are trivial numpy on 20 ms frames and can run inline; pitch is
computed once at the boundary over the buffered turn, or off-thread, never
per-frame on the event loop. Reliability is discounted when the audio was
clipped, when the rolling window truncated the segment, and when a checkpoint
fired on a ceiling rather than a model judgment.

Scope note: MVP-PLAN N4(d) explicitly defers pitch, energy, and voice quality as
post-MVP because they need raw-audio analysis. This prototype pulls part of that
forward on the grounds that raw audio is already in-process for smart turn, so
the marginal cost is small and the marginal signal is large.

## Speculation cadence

Today `_maybe_speculate` fires exactly once per turn and returns early
thereafter, triggered at `SPECULATIVE_MIN_WORDS`. That was sized for
push-to-talk, where pressing a button makes turns short and deliberate. Under
VAD, turns get longer and more meandering, so a read fired at word four is stale
by word sixty, fails the `material_change_threshold` check, and is discarded —
putting a full cold read on the speech path, which is the exact latency failure
this prototype otherwise avoids.

Changes:

- **Trigger on natural pauses, not a word count.** Every pause the analyzer
  classifies incomplete is a clause boundary and a free checkpoint. Re-fire
  there, so the read available at the true boundary is at most one clause stale.
  `SPECULATIVE_MIN_WORDS` survives as a floor, not as the trigger.
- **Cap the spend.** A per-turn maximum and a minimum word delta since the last
  read, so a stammer cannot trigger ten reads. Each read is `READER_SAMPLES`
  paraphrases plus a stakes call.
- **Split read from choose.** `decide()` currently fuses the expensive readers
  with the cheap gate-and-draw. Splitting it lets N speculative reads feed one
  draw, and lets boundary-only features — `turn_completion_confidence` most
  importantly — enter the vector without invalidating reads already paid for.
  Without this split, any boundary-measured feature forces a full re-read and
  the speculation is wasted.

The arm is still drawn exactly once per decision point. Repeated draws would
quietly change the exploration distribution — a series of draws kept as
last-of-N is not one honest sample from the posterior — and the tape's contract
is that the recorded arm is the one that actually governed what happened.

## Sequence: a completed utterance

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as Browser, mute control and session hook
    participant D as Daily WebRTC
    participant TG as TurnGate, state and barge-in
    participant ASR as Deepgram ASR
    participant AC as AcousticTracker
    participant AGG as User aggregator, VAD and smart turn
    participant DP as DecisionProcessor
    participant MEM as MemoryStore
    participant DEC as Kairos decider
    participant LLM as OpenRouterLLMService
    participant TTS as ElevenLabsTTSService

    Note over UI,D: Mic is open for the session unless muted

    U->>D: starts speaking
    D->>AGG: audio frames
    AGG->>AGG: Silero VAD detects speech onset
    AGG-->>TG: UserStartedSpeakingFrame
    TG-->>UI: state listening

    loop While speaking
        D->>ASR: audio frames
        D->>AC: audio frames
        AC->>AC: accumulate loudness, voicing, pause statistics
        ASR-->>DP: InterimTranscriptionFrame
        opt Pause classified incomplete, cap not reached
            AGG-->>DP: pause checkpoint
            DP->>MEM: for_turn on the partial transcript
            MEM-->>DP: TurnMemory
            DP->>DEC: read only, no draw
            DEC-->>DP: cached reader features
        end
    end

    AGG->>AGG: VAD reports silence, Smart Turn classifies complete
    ASR-->>DP: final TranscriptionFrame
    AGG-->>TG: UserStoppedSpeakingFrame
    TG-->>UI: state deciding
    AGG->>DP: context frame that would trigger inference
    Note over DP: Held, generation must not start yet

    DP->>AC: boundary acoustics and completion confidence
    AC-->>DP: prosody and acoustic feature slots
    DP->>DEC: choose, gate and draw over the six speech arms
    DEC-->>DP: arm and compiled system prompt
    DP->>DP: write trace row with decision_kind utterance

    DP->>LLM: LLMUpdateSettingsFrame with the system instruction
    DP->>TG: TurnSettledFrame has_content true
    TG-->>UI: state responding
    DP->>LLM: release the held context frame
    LLM-->>TTS: streamed response text
    TTS-->>D: 24 kHz audio
    TG-->>UI: state speaking
    D-->>UI: remote audio track
    UI-->>U: play response

    alt User talks over Kairos and passes the word gate
        AGG-->>TG: UserStartedSpeakingFrame
        TG->>TG: broadcast_interruption and record barge_in
        TG-->>UI: state listening
    else User backchannels below the word gate
        AGG->>AGG: no turn start and no interruption
        Note over TG: No barge_in signal is recorded
    else Response completes
        TG->>TG: record response_completed
        TG-->>UI: state idle
    end
```

## Sequence: a silence checkpoint

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as Browser
    participant TG as TurnGate
    participant AGG as User aggregator, VAD and smart turn
    participant DP as DecisionProcessor
    participant DEC as Kairos decider
    participant LLM as OpenRouterLLMService
    participant TTS as ElevenLabsTTSService

    U->>AGG: stops speaking mid-thought
    AGG->>AGG: Smart Turn classifies incomplete
    Note over AGG: The turn stays open

    loop Until resumed, completed, or the ceiling is reached
        DP->>DP: silence checkpoint timer elapses
        DP->>DEC: choose over hold_silence, give_space, prompt_gently
        DEC-->>DP: arm and compiled prompt

        alt hold_silence
            DP->>DP: write trace row with decision_kind silence_checkpoint
            DP->>TG: HoldingSilenceFrame
            TG-->>UI: state holding, giving you space to think
            DP->>DP: re-arm the next checkpoint with backoff
            Note over DP: No injection, no OpenRouter call, no TTS
        else give_space or prompt_gently
            DP->>DP: write trace row with decision_kind silence_checkpoint
            DP->>LLM: LLMUpdateSettingsFrame with the silence playbook
            DP->>LLM: run with the partial transcript
            LLM-->>TTS: one short line
            TTS-->>UI: audio
            TG-->>UI: state speaking then holding
            DP->>DP: re-arm the next checkpoint
        end
    end

    alt User resumes speaking
        AGG-->>TG: UserStartedSpeakingFrame
        TG-->>UI: state listening
        DP->>DP: record silence_resumed with the held duration
        Note over DP: Same turn continues, transcript keeps accumulating
    else Smart Turn later classifies complete
        Note over DP: Proceed to the utterance boundary path
    else Silence ceiling reached
        DP->>DP: record silence_abandoned and close the turn
    end
```

## Turn-decider state machine

The five conversational states of 001 remain, plus `Holding` for a chosen
silence and `Muted` for a deliberate, visible privacy posture.

```mermaid
stateDiagram-v2
    [*] --> Offline
    Offline --> Connecting: connect, create session, join Daily
    Connecting --> Idle: joined, mic live
    Connecting --> Error: session, permission, or Daily failure
    Error --> Connecting: user retries connect

    Idle --> Muted: user mutes, setLocalAudio false
    Muted --> Idle: user unmutes

    Idle --> Listening: VAD speech onset
    Listening --> Idle: speech ended with no transcript
    Listening --> Holding: classified incomplete and a checkpoint elapses
    Listening --> Deciding: Smart Turn classifies complete

    Holding --> Listening: user resumes speaking
    Holding --> Holding: hold_silence drawn, re-arm with backoff
    Holding --> Responding: give_space or prompt_gently drawn
    Holding --> Deciding: silence ceiling reached

    Deciding --> Responding: TurnSettledFrame has_content true
    Deciding --> Idle: empty transcript or silent-turn watchdog
    Responding --> Speaking: BotStartedSpeakingFrame, first audio
    Responding --> Idle: first-audio watchdog expires
    Responding --> Holding: silence arm spoke, still awaiting the user
    Speaking --> Idle: BotStoppedSpeakingFrame
    Speaking --> Listening: user speech passes the word gate, record barge_in
    Deciding --> Listening: user resumes speaking, begin newer turn
    Responding --> Listening: user resumes speaking, begin newer turn

    Idle --> Offline: disconnect or client leaves
    Listening --> Offline: disconnect or client leaves
    Holding --> Offline: disconnect or client leaves
    Deciding --> Offline: disconnect or client leaves
    Responding --> Offline: disconnect or client leaves
    Speaking --> Offline: disconnect or client leaves

    note right of Holding: A chosen silence, not a hang, the turn is still open and the transcript still accumulating
    note right of Deciding: Inference trigger is held here, reuse the cached reads, draw once, then install the playbook
```

## The timers, and the order they must be in

The most common way to get this wrong is to tune the wrong silence value. Seven
timers now touch a turn, five of them sit in a strict ordering chain, and that
ordering is load-bearing: if either library fallback fires before our ceiling,
the turn ends and the silence decision never happens at all. **The library
fallbacks must be raised well above the silence horizon, not left at their
defaults.**

| Timer | Job | Library default | Setting |
| --- | --- | ---: | --- |
| `VADParams.stop_secs` | Low-level "the audio went quiet" threshold feeding the analyzer | 0.2 s | Leave alone. Smart Turn v3 is trained against short VAD windows, and changing it invalidates the built-in STT p99 fallback timings. |
| `SILENCE_FIRST_CHECKPOINT_MS` | When the first silence decision runs | — | 1500 ms |
| `SILENCE_CHECKPOINT_BACKOFF` | Growth factor between checkpoints | — | 1.8 |
| `SILENCE_MAX_MS` | Our ceiling: the pause is over, decide the utterance | — | 45000 ms. **This is the timer that should actually fire.** |
| `SmartTurnParams.stop_secs` | The model's own fallback when it keeps saying incomplete | 3.0 s | Must exceed `SILENCE_MAX_MS`, or it pre-empts every silence decision. |
| `user_turn_stop_timeout` | Aggregator backstop for a turn that never finalizes | 5.0 s | Must exceed `SmartTurnParams.stop_secs`. At its default it would cut a thirty-second pause at five seconds regardless of everything else. |
| `TURN_STOP_AGGREGATION_MS` | Late Deepgram finals before settling | 250 ms | Keep. Orthogonal; it protects the transcript, not the boundary. |

Required ordering:

```
VADParams.stop_secs
  < SILENCE_FIRST_CHECKPOINT_MS
  < SILENCE_MAX_MS
  < SmartTurnParams.stop_secs
  < user_turn_stop_timeout
```

This should be validated at settings load and raise `ConfigError` rather than
producing a system that silently cuts people off.

## Signals and evidence

New signals, written through `TurnRecorder`:

- `endpoint_decision` — how the turn ended (`model` or `ceiling`), the trailing
  silence, and the completion confidence at the boundary.
- `silence_resumed` — the user resumed speaking after a held silence, with how
  long was held and how many checkpoints preceded it. The primary reward channel
  for `hold_silence`: resuming means the space was correctly given.
- `silence_abandoned` — the ceiling was reached with no resumption. Evidence
  that holding was the wrong read, or that the person disengaged.
- `user_resumed_after_close` — speech within a short window after the turn was
  closed and before Kairos produced audio. The cleanest evidence of a premature
  cut, and distinct from `barge_in`, which is evidence about the *response*.

Existing signals gain boundary meaning once joined to `endpoint_decision`:
`barge_in`, `rephrase` (the answer addressed half a thought), and
`response_completed`.

## Configuration

New environment variables, all with defaults, following the existing
`AgentSettings` pattern. These are added to `.env.example` in the same change
that implements them, not in this document.

| Variable | Purpose | Proposed default |
| --- | --- | --- |
| `TURN_MODE` | `push_to_talk` or `smart_turn`; keeps 001 runnable as the control condition | `smart_turn` |
| `VAD_STOP_SECS` | Silero silence threshold; exposed for experiments, expected to stay put | 0.2 |
| `VAD_CONFIDENCE` | Silero speech-probability threshold | Library default |
| `SMART_TURN_STOP_SECS` | The model's fallback; raised so it never pre-empts a silence decision | 60.0 |
| `SMART_TURN_PRE_SPEECH_MS` | Audio retained before detected speech onset | Library default |
| `SMART_TURN_MAX_DURATION_SECS` | Rolling-window cap for long utterances | 8.0 |
| `SILENCE_FIRST_CHECKPOINT_MS` | When the first silence decision runs | 1500 |
| `SILENCE_CHECKPOINT_BACKOFF` | Growth factor between checkpoints | 1.8 |
| `SILENCE_MAX_MS` | Ceiling after which the utterance is decided regardless | 45000 |
| `SILENCE_MAX_CHECKPOINTS` | Hard cap on silence decisions per turn | 6 |
| `USER_TURN_STOP_TIMEOUT_S` | Aggregator backstop, raised above every other timer | 90.0 |
| `INTERRUPT_MIN_WORDS` | Words required to interrupt while the bot is speaking | 3 |
| `SPECULATIVE_MAX_READS` | Cap on speculative reads per turn | 4 |
| `SPECULATIVE_MIN_WORD_DELTA` | New words required since the last read before re-firing | 5 |
| `RESUME_AFTER_CLOSE_MS` | Window in which resumed speech counts as a premature cut | 1500 |
| `ACOUSTIC_PITCH_ENABLED` | Whether tier-2 pitch features are computed | false initially |

Deprecated when `TURN_MODE=smart_turn`: the `kairos.ptt` app message and the
browser's `MIC_CLOSE_DELAY_MS` tail, both of which exist only to protect an
explicitly closed mic.

## Components

| Concern | Change |
| --- | --- |
| `_user_aggregator_params` | Replace the external turn strategies and `vad_analyzer=None` with `SileroVADAnalyzer`, VAD plus transcription start strategies, `MinWordsUserTurnStartStrategy` as the interruption gate, and `TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3(...))` |
| `DecisionProcessor` | Moves downstream of the aggregator; holds the inference-triggering frame; owns the silence checkpoint timer and the re-speculation cadence |
| `decide()` in `orchestrator.py` | Split into `read()` (expensive, speculative, repeatable) and `choose()` (cheap, once per decision point) |
| `AcousticTracker` | **New.** Taps `InputAudioRawFrame` for loudness, voicing, pause statistics, and the turn model's confidence; exposes them as `(value, reliability)` slots |
| `readers_prosody.py` | Extend with the acoustic slots; add them to `_BASELINE_SIGNALS` so they z-score idiographically |
| `ProsodyTimings` / `ReaderInput` | New optional acoustic fields, all defaulting to `None` so absence stays distinguishable from zero |
| `ARMS` and `sensei/` | Three new arms with playbooks and rubrics: `hold_silence`, `give_space`, `prompt_gently` |
| `gate.py` | Feasible set becomes decision-kind aware: speech arms at a boundary, silence arms at a checkpoint, with `hold_silence` as the never-empty guarantee at checkpoints |
| `Trace` / models | Add `decision_kind`; allow a trace row with no response |
| `TurnGate` | Stops synthesizing turn frames and handling press/release; gains the `holding` notification; keeps bot-speaking tracking, barge-in, first-audio timing, and watchdogs |
| `TurnRecorder` | Adds `on_endpoint_decision`, `on_silence_resumed`, `on_silence_abandoned`, `on_user_resumed_after_close` |
| `SessionTimingTracker` | `open_turn()` / `close_turn()` driven by VAD onset and turn end rather than button edges |
| `pipeline.py` | Drops the push-to-talk `on_app_message` handler in smart-turn mode; branches construction on `TURN_MODE` |
| `AgentSettings` | Adds the variables above, plus validation of the timer ordering |
| `useKairosSession` | Mic stays live after join; talk toggle becomes mute; `kairos.ptt` and the mic-close timer removed |
| `turn-machine.ts` | Drops `talk-start` / `talk-end`; adds `holding` and `muted`; the agent becomes the sole authority on conversational phase |
| `AgentStateMessage` schema and generated types | Regenerated for the new `holding` state via `export_schemas.py` and `bun run generate:types` |
| `Orb`, `phaseLabel`, `TalkButton` | `holding` renders as attentive and patient, not as work in progress; the control communicates mute |
| Migration | New signal detectors and the `decision_kind` column |
| `verify_agent.py` | Extends to cover the new invariants below |

## Latency budget

Targets carry over from 001 so the prototypes stay comparable. Push-to-talk met
the endpointing target only by delegating the problem to the user; 002 takes
that cost back.

| Step | Target | Expected under 002 | Notes |
| --- | ---: | ---: | --- |
| End-of-turn detection | <300 ms | 200 ms VAD silence, plus smart-turn inference, plus transcript wait | Sub-100 ms CPU inference is documented for Smart Turn v3. The transcript wait is usually the largest and most variable term and belongs to the STT provider. To be measured. |
| Silence checkpoint decision | not on the critical path | One `choose()` per checkpoint | The person is thinking; latency here is nearly free. It costs LLM budget, not perceived responsiveness. |
| Memory retrieval | <150 ms | Unchanged in kind; still not instrumented | Should be instrumented here, since endpointing now competes for the same budget. |
| Acoustic features | <20 ms | Tier 1 inline; tier 2 off-thread | If tier 1 cannot hold this on the deployed container it does not belong inline. |
| LLM response start | <400 ms | Unchanged | Cannot start before the playbook is installed. Re-speculation should make a discarded read rarer than in 001. |
| TTS first audio | <200 ms | Unchanged | ElevenLabs starts on the first sentence. |
| Speech end to first audible response | <1000 ms | Measured per turn; expected to rise versus 001 | Speech end now means a detected boundary rather than a button release, so the number is comparable in units but not in provenance. Turns ending in `hold_silence` must be excluded from this percentile or they will destroy it. |

## Acceptance criteria

1. Generation never begins before the winning playbook is installed. With the
   decision layer deliberately slowed, no response text is produced until the
   settings delta has been pushed.
2. A decision failure still yields an answer, on the previous system
   instruction, exactly as in 001.
3. A mid-utterance pause longer than `VADParams.stop_secs` but classified
   incomplete does not end the turn, and the accumulated transcript covers the
   whole utterance rather than the fragment before the pause.
4. A 30-second thinking pause is survivable end to end: the turn stays open,
   checkpoints fire on the backoff schedule, and neither library fallback
   pre-empts the ceiling.
5. `hold_silence` produces no OpenRouter call, no TTS frame, and no audio, and
   the client observes the `holding` state.
6. A held silence followed by resumed speech continues the *same* turn and
   writes `silence_resumed`; the eventual boundary row carries the full
   transcript.
7. Speculative reads re-fire at pauses, respect the per-turn cap, and are still
   reused when the final transcript has not moved materially. The
   reuse-versus-cold-read gap from `verify_agent.py` remains visible.
8. A single-word backchannel while the bot is speaking produces no interruption
   and no `barge_in`; speech above the word gate produces both.
9. Every decision point writes exactly one trace row with the correct
   `decision_kind`; a silence-checkpoint row is never counted as an utterance.
10. Acoustic features are absent rather than zero when unmeasured, and carry
    reduced reliability when the segment was truncated or the ceiling fired.
11. Misordered timer settings fail fast at startup with a `ConfigError`.
12. Muting genuinely stops audio at the browser, and no turn starts while muted.

## Open questions to resolve during implementation

Library behavior to confirm against the pinned Pipecat version rather than
assume:

- Which frame the aggregator emits to trigger inference, and whether holding it
  downstream cleanly defers generation.
- Whether interim and final transcription frames are forwarded past the
  aggregator, which option B depends on for speculative reads.
- Whether the deferred-detector plus external-completion API of option C is
  public and behaves as documented.
- Whether the analyzer exposes its completion *probability* or only a
  classification. Several tier-1 features degrade to a boolean if not.
- Whether mid-turn incomplete classifications are observable to our processors,
  which the whole re-speculation cadence depends on.
- Whether `user_turn_stop_timeout` runs from turn start or from last activity;
  the former is more hostile to long thinking pauses.
- Whether Deepgram finalization short-circuits the strategy's STT wait.
- Whether `LocalSmartTurnAnalyzerV3` inference stays off the critical path on
  the deployed container, and whether `cpu_count` above 1 is warranted there.

Design questions to settle with the tape rather than by argument:

- Whether `give_space` and `prompt_gently` should be gated out on high-stakes
  turns, as the constitution arguably already implies.
- Whether a silence-checkpoint row should feed θ for the speech arms at all, or
  live in a separate posterior namespace.

## Deliberately out of scope

- Speech-to-speech realtime models. Keeping the cascade means 001 remains a
  valid control for judging whether hands-free endpointing alone changed the
  conversation.
- Full-duplex behavior — backchannels from Kairos, speaking and listening at
  once. `hold_silence` is the nearest thing here, and it is deliberately a
  *decision not to speak* rather than concurrent speech.
- A per-user learned patience *scalar*. Superseded: patience is now expressed as
  repeated `hold_silence` draws, which the bandit already personalizes.
- Credit assignment for silence arms. The signals are emitted here; the night
  shift learning from them is an N14/N15 dependency.
- Tier-3 acoustic embeddings from inside the ONNX model.
