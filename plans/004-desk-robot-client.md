---
plan_id: "004"
title: "Kairos on a desk robot (Reachy Mini)"
status: "exploration — nothing here is implemented, bought, or tested on hardware"
as_of: "2026-11-24"
source_commit: "51b9c76"
touches_live_path: "no — document only"
depends_on: "plan 003 (device identity G7, hands-free G5, time pressure G18, intention reader G20)"
---

# Plan 004: Kairos on a desk robot (Reachy Mini)

**Question.** Once [plan 003](003-global-voice-intelligence-layer.md) exists, what
would it take to put Kairos in an always-on robot on Dean's desk?

**Short answer.** Nothing fundamental is in the way. The robot is a fourth client next
to the web page, the Mac app, and the phone: a microphone, a speaker, and a body, all
talking to the same Kairos. Five things would have to be true.

1. **A client that is not a browser can open a session.** Today a session needs a
   token that only Google sign-in in a browser can produce.
2. **A small robot client carries audio** between Reachy's SDK and the same Daily room
   the browser joins. Kairos's pipeline does not change.
3. **Something on the desk decides when Kairos is being addressed.** A local wake
   word, so no audio leaves the room until he says it.
4. **Turn-taking is hands-free** for the follow-up, which is plan 003's G5.
5. **The body shows what Kairos is doing, and nothing else.** The camera stays off
   until Dean decides otherwise.

The first three do not need plan 003 at all. A wake-word client on the Mac mini's own
microphone can be built against today's Kairos, before any robot is bought.

**How this was investigated.** Kairos's client protocol, talk gate, session route, and
sign-in were read on `main`. The installed Pipecat was checked for wake-word support
and the Daily Python client. Reachy Mini's, openWakeWord's, and Daily Python's docs
were read through Context7. **No hardware was involved**; section 8 lists what that
leaves unverified.

---

## 1. What exists that this builds on

### 1.1 In Kairos

| Piece | What the code does | Where |
| --- | --- | --- |
| Client protocol | Two typed messages. Client to agent: `kairos.ptt` with `down` or `up`. Agent to client: `kairos.state` with `idle`, `listening`, `deciding`, `responding`, `speaking`. | [messages.py](../api/kairos/agent/messages.py) |
| Talk gate | `down` opens the user's turn and cancels Kairos's speech if it is talking. `up` closes the turn. | [turn_gate.py](../api/kairos/agent/turn_gate.py) |
| Opening a session | `POST /sessions` returns a Daily room and a token. The request carries no identity; the caller is whoever the bearer token says. | [app.py](../api/kairos/service/app.py), [schemas.py](../api/kairos/service/schemas.py) |
| Sign-in | The bearer token comes only from `POST /auth/google`, lasts 30 days, and has no refresh. | [auth.py](../api/kairos/service/auth.py) |
| Audio | 16 kHz in, 24 kHz out. | [settings.py](../api/kairos/agent/settings.py) |
| Session lifetime | A session ends itself after 300 s of silence. The first turn of every session is allowed 6 s of extra latency for one-time costs. Conversation context does not carry between sessions. | [settings.py](../api/kairos/agent/settings.py) |

### 1.2 In Reachy Mini (from its docs)

| Concern | What the docs say |
| --- | --- |
| Audio from Python | `mini.media.get_audio_sample()` returns float32 samples at 16 kHz; `push_audio_sample()` plays float32 at 16 kHz and does not block. |
| Echo | The microphone array is based on the reSpeaker XMOS XVF3800. By default it cancels the robot's own speaker out of the microphone signal. |
| Who is speaking, and from where | `get_DoA()` returns a direction of arrival (left to right) and whether speech is detected. |
| Body | `goto_target()` and `set_target()` move the head, the two antennas, and the body yaw. |
| Camera | `get_frame()` returns an image. |
| Two versions | Lite is tethered by USB and "requires a computer to run its intelligence". Wireless has a Raspberry Pi Compute Module 4, a battery, and Wi-Fi. |
| Architecture | A daemon owns the motors, camera, and audio, and serves `:8000`. On Lite it runs on the host computer; on Wireless, on the robot. A remote client gets audio and video over WebRTC instead of locally. |
| Apps | An app is a Python subclass with one `run()` method. **Only one app runs at a time.** One app can be set to start automatically. |

### 1.3 Six findings that shape the design

1. **The protocol is already what a robot needs.** `kairos.ptt` is two values, and the
   five `kairos.state` values are exactly the five things a body should show.
2. **So a first version needs no change to turn-taking.** The wake word sends `down`.
   End of speech, detected on the robot, sends `up`. Saying the wake word while Kairos
   is talking interrupts it, because that is what `down` already does.
3. **Sign-in is the one real server change.** A headless device cannot do Google
   sign-in. Plan 003's G7 already calls for a device identity for the Mac broker; the
   robot should use the same mechanism, not a second one.
4. **Pipecat's built-in wake phrase is the wrong tool here.** It matches the phrase in
   transcripts, so the microphone would stream to the speech-to-text vendor all day.
   The wake word has to be detected on the desk.
5. **One session per wake word would be slow and forgetful.** Every new session pays
   the cold start, and "what was that again?" two minutes later would arrive with no
   memory of the previous exchange.
6. **Anyone can talk to a robot on a desk.** Kairos's tape and memory are per user. A
   guest's words would be written to Dean's tape and derived into facts about Dean.

---

## 2. Proposed shape

```mermaid
flowchart TD
    subgraph DESK ["On the desk"]
        MIC["Microphone array with echo cancellation"]
        SPK["Speaker"]
        BODY["Head and antennas"]
    end

    subgraph CLIENT ["Robot client - new, runs on the Mac mini or on the robot"]
        WAKE["Local wake word"]
        ENDP["Local end-of-speech detector"]
        BRIDGE["Audio bridge"]
        POSE["Posture controller"]
    end

    subgraph KAIROS ["Kairos - unchanged pipeline"]
        API["Session API with device credential"]
        ROOM["Daily room"]
        AGENT["Agent - decision layer, model, voice"]
    end

    MIC --> WAKE
    MIC --> ENDP
    MIC --> BRIDGE
    WAKE -->|"kairos.ptt down"| ROOM
    ENDP -->|"kairos.ptt up"| ROOM
    BRIDGE -->|"audio, only while the turn is open"| ROOM
    ROOM --> AGENT
    AGENT --> ROOM
    ROOM -->|"audio"| BRIDGE
    BRIDGE --> SPK
    ROOM -->|"kairos.state"| POSE
    POSE --> BODY
    CLIENT -->|"open session"| API
```

The **robot client** is one small Python program. It joins the room with the Daily
Python library, which offers a virtual microphone and a virtual speaker at a chosen
sample rate, so the bridge is a format conversion and a resample from 24 kHz to 16 kHz.

It is a separate package from `api/`, because it runs on a different machine and its
dependencies (the Reachy SDK, a wake-word model) do not belong in the API image.

---

## 3. When Kairos is listening

### 3.1 Activation

| Option | What leaves the desk | Verdict |
| --- | --- | --- |
| Local wake word (openWakeWord, a custom "hey Kairos" model) | Nothing until it fires | **Recommended** |
| Pipecat's wake phrase on transcripts | All audio, all day, to the speech-to-text vendor | No |
| Start on any speech | All speech in the room | No. Prototype 002 already names open mic as a privacy change |
| A clap or whistle | Nothing until it fires | Parked. Possible later as a second trigger |

A custom wake-word model is trained from synthetic speech plus a large amount of
negative audio. Its false-accept rate has to be measured on a real day of desk audio,
because **a false accept is a privacy event, not only an annoyance**: it sends room
audio off the desk to the vendors on the voice path.

### 3.2 Two stages of turn-taking

| | Stage 1 | Stage 2 |
| --- | --- | --- |
| Needs | Today's Kairos plus a device credential | Plan 003's G5 (prototype 002) |
| Start of turn | Wake word sends `down` | Wake word opens a listening window |
| End of turn | Local detector sends `up` after a pause | Kairos's own endpointing decides |
| Follow-up | Wake word again | Just keep talking until the window closes |
| Interrupting | Wake word while it speaks | Speaking over it, past the word gate |
| Weak point | A fixed pause cuts him off mid-thought | Depends on echo cancellation holding up (spike R2) |

Stage 1 is deliberately crude and worth building anyway: it proves the client, the
sign-in, and the wake word on the desk before the harder turn-taking work lands.

When the window closes in stage 2, the microphone is gated on the robot, not merely
ignored by the server. Prototype 002 requires that for the browser; the same rule
applies here.

### 3.3 Sessions

Always-on does not mean an always-open session, and one session per wake word is too
slow and too forgetful (finding 5).

**Position.** Keep one session warm while Dean is at the desk, and let it end when he
leaves. That needs two things: the idle timeout becomes a per-client setting, and
"at the desk" needs evidence, which is the wake word's own recency at first and the
presence signal in section 5 later. What a warm, silent session costs per hour was
not measured (spike R4).

---

## 4. The body

**The body shows Kairos's turn state, not feelings.**

| `kairos.state` | Posture |
| --- | --- |
| `idle` | Resting, head down |
| `listening` | Head up, turned toward the voice using the direction of arrival |
| `deciding` | Still |
| `responding` | Still |
| `speaking` | Head up, small natural motion |

- **Why so plain.** The constitution's rule 6 forbids claiming feelings Kairos does
  not have. Antennas that perform delight or concern are that claim made with a body.
  The agent's settings already leave the greeting empty for the same reason: an
  opening line is a performance.
- **It does real work.** Prototype 002 requires that "I am hearing you" be
  unmistakable. A head that lifts when the microphone opens is a better indicator than
  anything on a screen.
- **The model does not drive the motors.** Posture follows `kairos.state` and nothing
  else. No tool lets the voice model move the head in the first version.
- **Still read-only.** Moving its own head changes nothing in any application. In
  plan 003's terms (section 4.3) it is neither navigate nor modify.
- **Quiet while listening.** Whether servo noise reaches the microphones is unknown
  (spike R5), so the body holds still while the turn is open.

---

## 5. What the robot adds to plan 003

- **Which client a turn came from.** `SessionRequest` carries nothing today. A
  `client` value (web, mac, phone, robot) on the session and on every trace row gives
  plan 003's intention read (its section 3.4) its "device" evidence. A turn at the
  desk robot most likely means mid-work, so time pressure stays on.
- **Presence.** The robot is the one client that could know Dean is at the desk
  without him doing anything. That is evidence for the intention read and for when to
  keep a session warm. It needs the camera or the microphones' speech detection, so
  it waits on decision 3.
- **A way to signal without speaking.** Plan 003 leaves open whether Kairos may start
  a conversation (its decision 12). A robot offers a middle option: a silent cue, such
  as lifting its head when an agent finishes, that Dean can ignore.
- **The camera is a new kind of observation.** Plan 003's privacy rules cover apps,
  paths, and projects. A camera sees the room, other people, and paper. It is off in
  this plan, and turning it on is a decision with its own allowlist and its own
  visible indicator.

---

## 6. Lite or Wireless

| | Lite | Wireless |
| --- | --- | --- |
| Where the client runs | On the Mac mini | On the robot, or on the Mac mini over WebRTC |
| Fits plan 003 | The Mac mini is already always on and already hosts the context broker | A second always-on computer to keep updated |
| If the Mac mini is off | The robot is off too | The robot still reaches Kairos and its memory |
| Risk | Tied to the desk | Whether the Compute Module 4 can run the wake word, the bridge, and the Daily client together (spike R6) |
| Placement | Next to the Mac mini | Anywhere with Wi-Fi |

**Position.** Lite, if it lives on the desk beside the Mac mini, because it adds no
second computer and no capacity risk. Wireless only if he wants it away from the desk.
Prices and availability were not checked.

A separate reSpeaker microphone is not needed for the first experiments. The Mac
mini's own microphone is enough to build the client and the wake word, and Reachy's
array is based on the same part.

---

## 7. Phases

```mermaid
graph TD
    subgraph P3 ["From plan 003"]
        G5["G5 Hands-free turn-taking"]
        G7["G7 Device identity"]
        G20["G20 Intention reader"]
    end

    subgraph R0 ["Phase R0 - No robot yet"]
        H1["H1 Device credential for sessions"]
        H2["H2 Headless client on the Mac mini - wake word to kairos.ptt"]
        H3["H3 Client kind on sessions and traces"]
    end

    subgraph R1 ["Phase R1 - The robot as microphone, speaker, and body"]
        H4["H4 Reachy audio bridge"]
        H5["H5 Posture from kairos.state"]
        H6["H6 Starts on its own, warm session while at the desk"]
    end

    subgraph R2 ["Phase R2 - Hands-free"]
        H7["H7 Follow-up window without the wake word"]
        H8["H8 Interrupting by voice"]
    end

    subgraph R3 ["Phase R3 - Presence, needs decisions"]
        H9["H9 Presence signal"]
        H10["H10 Silent cue when something is ready"]
    end

    G7 --> H1
    H1 --> H2
    H1 --> H3
    H2 --> H4
    H4 --> H5
    H4 --> H6
    G5 --> H7
    H6 --> H7
    H7 --> H8
    H3 --> G20
    H6 --> H9
    H9 --> H10
```

Milestones:

- **R0 — No browser.** At the desk, with no browser open, say the wake word, ask a
  question, and hear the answer through the Mac mini.
- **R1 — It is the robot.** The same through Reachy. It lifts its head when it is
  listening, holds still while deciding, and rests when done. Nothing is sent before
  the wake word.
- **R2 — A conversation.** A follow-up question with no wake word, and an
  interruption by voice.

R0 needs no purchase and none of plan 003 beyond the device credential, which could be
pulled forward. R2 is blocked on plan 003's G5.

---

## 8. What was not verified

- Anything on real hardware. No robot was bought or borrowed.
- Whether the Lite's microphones match the Wireless array. The Lite's docs point to
  the Wireless page for audio controls, which suggests the same part, but do not say.
- Whether the Lite's daemon runs well on macOS.
- Whether echo cancellation is good enough that Kairos's own voice does not trigger
  the wake word or the end-of-speech detector.
- Whether the Daily Python library and a wake-word model run on the Wireless robot's
  Compute Module 4.
- How well a synthetic-speech wake word handles the word "Kairos".
- What a warm, silent session costs, and how long a cold start actually takes.
- Whether the robot has a hardware mute.
- Prices, availability, and shipping.

---

## 9. Spikes

| Id | Question | How | Needs the robot | Decides |
| --- | --- | --- | --- | --- |
| R1 | Can a headless client hold a Kairos conversation? | Daily Python client with the Mac mini's microphone and speaker, sending `kairos.ptt` by keypress | No | Whether section 2 holds |
| R2 | Does Kairos's own voice trigger the wake word or the end-of-speech detector? | Play Kairos's replies through the robot and count triggers | Yes | Whether stage 2 can interrupt by voice |
| R3 | How often does a "hey Kairos" model fire by mistake, and how often does it miss? | Train one, then run it over a recorded working day | No | The wake phrase, and whether a second check is needed |
| R4 | Warm session or one per wake word? | Measure cold start to first audio, and the hourly cost of a silent session | No | Section 3.3 |
| R5 | Does servo noise reach the microphones? | Record while moving, compare transcripts | Yes | Whether the body may move while listening |
| R6 | Can the Compute Module 4 run the whole client? | Run it and watch load and audio dropouts | Yes, Wireless | Lite or Wireless |

R1, R3, and R4 can be done today on the Mac mini.

---

## 10. Decisions for Dean

1. **Lite or Wireless.** Lite beside the Mac mini (recommended), or Wireless.
2. **Wake phrase.** "Hey Kairos" (recommended, pending spike R3), or something easier
   for a model to tell apart.
3. **Camera.** Off (recommended for the first version), or on for presence only, or
   on for looking at things.
4. **How expressive the body is.** Turn state only (recommended), or gestures chosen
   by the model.
5. **Other people's voices.** Accept and flag robot sessions so they can be excluded
   from derivation (recommended to start), or add speaker verification before anything
   is written to the tape.
6. **Session lifetime.** One warm session while at the desk (recommended), or one per
   wake word.
7. **The silent cue.** Whether the robot may signal that something is ready. This is
   the same decision as plan 003's decision 12, with a quieter option.
8. **Order.** Phase R0 now, ahead of plan 003, or everything after it.

---

## Sources

- Reachy Mini Python SDK, audio, camera, and motion:
  https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/SDK/python-sdk.md
- Reachy Mini architecture, daemon and client:
  https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/SDK/core-concept.md
- Reachy Mini media backends:
  https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/SDK/media-architecture.md
- Reachy Mini apps:
  https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/SDK/apps.md
- Reachy Mini microphones and echo cancellation:
  https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/platforms/reachy_mini/media_advanced_controls.md
- openWakeWord, usage and training: https://github.com/dscripka/openwakeword
- Daily Python, virtual devices: https://github.com/daily-co/daily-python
