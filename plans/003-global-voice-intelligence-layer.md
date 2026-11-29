---
plan_id: "003"
title: "Kairos as a global, read-only voice intelligence layer"
status: "exploration — nothing here is implemented; two decisions are recorded in section 12"
as_of: "2026-11-21"
source_commit: "b81d65d"
touches_live_path: "no — document only"
answers: "the Global Voice Intelligence Layer handoff, sections A to G"
revised: "2026-11-21 — conversation intentions and the answer-first rule (3.4, 4.4, 7, 9 to 12); 2026-11-24 — S1 decision and spike results S1, S2, S3, S6, S8 (3.2, 7.4, 10.1, 12)"
---

# Plan 003: Kairos as a global, read-only voice intelligence layer

**Question.** What would have to be true, technically and architecturally, to turn
Kairos into a global, deeply personalized, read-only voice layer that understands
Dean's work across applications and helps him improve how he thinks over time?

**Short answer.** Seven things, in dependency order. None exists today. The first three
are mostly plumbing; the last four are design.

1. **The voice model can call tools, and slow tools do not hold the conversation.**
   Today the main model has no tools at all.
2. **A read-only context broker runs on the Mac** and answers from structured sources
   (CLIs, files, memory APIs) before it ever looks at a screen. The flagship scenario,
   Orca across Claude and Codex, needs no screen reading.
3. **Phone and Mac reach the same agent, and the agent reaches the Mac without inbound
   ports.**
4. **The tape widens.** What Kairos retrieved, and what Dean asked in other tools,
   become tape rows. Claude Mem stays its own store and is queried live.
5. **The learning loop actually runs.** Derivation is scheduled, and a new
   knowledge-state layer is derived under the same provenance rules as facts and traits.
6. **Read-only is enforced by construction, and observed content is treated as
   untrusted input.** A system that cannot write can still leak.
7. **Kairos infers what the conversation is for, and never trades the answer for the
   lesson.** In the moment the answer wins; the improving happens later, on what
   recurs, when there is slack.

**How this was investigated.** The code on `main` was read directly: all of
`api/kairos/agent/` and `api/kairos/memory/`, the decision orchestrator, the models,
the repository interface, session plumbing, and the browser session hook, plus
`MVP-PLAN.md`, both prototypes, and the two plans on the unmerged
`laya-move-candidate` branch. On this Mac, the Claude Mem database (schema and
aggregate counts only, no content), its worker API, the Orca CLI, and the installed
Pipecat package were inspected. Pipecat's current docs were read through Context7, and
two web searches covered Clicky and macOS screen access. Anything marked
*(unverified)* was not tested; section 9 lists all of it.

---

## 1. What exists today (handoff section D)

### 1.1 Voice

| Concern | What the code does | Where |
| --- | --- | --- |
| Orchestration | Pipecat 1.6.0 pipeline, one asyncio task per conversation inside the FastAPI process. The runner is injected, so a conversation can move to another process or machine without rewriting the manager. | [pipeline.py](../api/kairos/agent/pipeline.py), [sessions.py](../api/kairos/service/sessions.py) |
| Transport and client | Daily WebRTC. One client: the Next.js page using `daily-js`, behind Google sign-in. `POST /sessions` returns a room and a token. | [use-kairos-session.ts](../src/hooks/use-kairos-session.ts) |
| Speech in and out | Deepgram `nova-3-general` with filler words kept, then ElevenLabs `eleven_flash_v2_5` at sentence boundaries. | [settings.py](../api/kairos/agent/settings.py) |
| Turn-taking | A talk toggle. VAD is off (`vad_analyzer=None`). Hands-free endpointing is designed in [prototype 002](../prototypes/002-vad-smart-turn-hands-free.md) and not built. | [pipeline.py](../api/kairos/agent/pipeline.py) |
| Per-turn judgment | Readers, calibration, constitution gate, Thompson draw over six moves, then the winning playbook becomes the system instruction. The stop frame is held so generation cannot start before the playbook lands. Readers run speculatively during speech. | [decision_processor.py](../api/kairos/agent/decision_processor.py), [orchestrator.py](../api/kairos/decision/orchestrator.py) |
| Model | One OpenRouter model, built with an empty `LLMContext()`. **No tools are registered anywhere.** No web search, no retrieval beyond the memory block, no background work. | [pipeline.py](../api/kairos/agent/pipeline.py) |
| Conversation memory | The in-session context only. Nothing carries between sessions except the digests below. | — |

### 1.2 Memory

| Layer | What it holds | How it is made | Where |
| --- | --- | --- | --- |
| 0. Tape | `traces` (transcript, features, move, response, latencies) and `signals` (`barge_in`, `rephrase`, `response_completed`). Kairos voice turns only. | Written per turn; never edited. | [models.py](../api/kairos/models.py) |
| 1. Facts | Atomic claims *about the person*, with precision split by channel (behavioral, stated, user-confirmed), a tape-verifiable flag, commitment status, and the trace ids behind them. | One structured LLM call per 40-turn chunk, then a deterministic merge at cosine 0.9. Replaced wholesale each run. | [facts.py](../api/kairos/memory/facts.py) |
| 2. Traits | A base tendency plus if-then exceptions and an evidence scope. | The LLM proposes; numerics decide. Clustered contradictions become exceptions, diffuse ones cut precision, a change-point demotes older evidence. | [traits.py](../api/kairos/memory/traits.py) |
| 3. Narrative | At most 150 words, cited, versioned. Reaches the system prompt only, never the readers. | Re-derived from traits and facts. | [narrative.py](../api/kairos/memory/narrative.py) |
| Retrieval | Top 6 facts by similarity weighted by precision, top 4 traits by precision alone, loaded once per session. | In-process ranking, one embedding per turn. | [retrieval.py](../api/kairos/memory/retrieval.py) |
| The Mirror | Confirm, contest, annotate. Edits live in an append-only log and are replayed onto every fresh derivation. | — | [mirror.py](../api/kairos/memory/mirror.py) |

### 1.3 Planned in MVP-PLAN but absent from the code

- **The night shift (N14 to N17).** There is no `nightshift` package. `record_outcome`
  in [bandit.py](../api/kairos/decision/bandit.py) is the only writer of θ and its only
  caller is `scripts/verify_gate_bandit.py`. In practice every draw comes from the
  population prior: the dice are never trued. The local dev database agrees (0 `theta`
  rows).
- **A schedule.** The digest runs from `make digest`, the Mirror's refresh button, or a
  manual Railway redeploy. `railway.digest.json` has no cron.
- **Phase 5** (playbook evolution, onboarding, the eval suite), **prototype 002**, and
  the **Laya candidate** (offline only, on its own branch).

### 1.4 Outside Kairos, on this Mac

| System | What was found | Why it matters |
| --- | --- | --- |
| Claude Mem 13.14.0 | A local SQLite store with full-text indexes, a worker HTTP API on `localhost:37701` (search, timeline, recent context, prompts, observations, summaries), and a mirror in Chroma Cloud. It holds 990 sessions (237 Claude, 103 Codex since 2026-09-09, 650 Cursor through 2026-10-08), 11,568 observations, 1,901 session summaries, and **10,137 verbatim user prompts** with timestamps. | The summaries answer "what was decided". The prompts are a second tape: a timestamped record of what Dean asked, in his own words. |
| Chroma Cloud path | [memory_search.py](../.cursor/scripts/memory_search.py) already queries the mirror from a machine that is not the Mac. | Memory stays reachable when the Mac is off. |
| Orca 1.4.262 | `orca terminal list` returns 11 live terminals with worktree path, branch, title, and preview. `orca terminal read --screen --json` returns the rendered screen. `orca serve` runs headless with pairing codes. `orca search` (full text over agent sessions) returned nothing on 2026-11-21 because its index was disabled; **by 2026-11-24 the index was enabled with 567 entries** (spike S2, section 10). | A structured, scriptable read path for the flagship scenario. Write verbs exist too (`terminal send`, `--grant-desktop-control`), so read-only has to be enforced by us. |
| Agent transcripts | Claude Code sessions as JSONL under `~/.claude/projects`, Codex sessions under `~/.codex/sessions`. | Verbatim source of truth behind Claude Mem's summaries. |
| Clicky | `HeyClicky.app` is installed. The original repository is MIT-licensed (a push-to-talk desktop companion on Claude, AssemblyAI, and ElevenLabs); newer work appears to be closed. | A reference for the Mac shell (hotkey and overlay), not for the architecture. |
| Hardware | Mac mini, Apple M6, 24 GB, macOS 27.2.1, Ollama with local models. | Always-on host; a fully local voice stack is plausible. |

### 1.5 Seven findings that change the design

These come from reading the code against the handoff, and none is visible from the
README.

1. **The memory is about the person in the relationship, not about the work.** The
   extraction prompt asks for commitments, preferences, and how he responds to
   challenge. There is no notion of project, topic, or "asked this before". The
   *discipline* (provenance channels, re-derivation, tape click-through) transfers to
   the new goals; the *content* does not.
2. **Almost all the longitudinal evidence about how Dean thinks is outside Kairos.**
   The local dev database holds 13 voice turns from two sessions in July. Claude Mem
   holds 10,137 prompts. (Production was not checked.) None of the outside evidence is
   speech.
3. **The readers cannot see context, so a deictic question looks ambiguous.** "What's
   happening in that session?" scatters widely across interpretations, which favors the
   `clarify` move, when a lookup would have resolved it. Context has to reach
   perception, not only the reply.
4. **A late tool result arrives outside any user turn.** Pipecat injects it and runs
   inference again. The system instruction at that moment is whatever playbook the
   last turn installed, possibly `push_back`. Kairos's "decide before generate"
   guarantee does not cover this path yet.
5. **The tape assumes one row per thing said.** It has nowhere to record what was
   looked up, so an answer grounded in a terminal or a memory hit could not be replayed
   or audited.
6. **Re-deriving everything from scratch stops scaling the day outside evidence
   arrives.** `DIGEST_MAX_TRACES` is 10,000, already below the prompt count, and one
   extraction call per 40 turns means roughly 250 calls per run for prompts alone.
7. **Kairos's stance is a sensei, not a butler.** The system prompt says its purpose is
   "to sharpen this person's own judgment, not to be needed by them". That is exactly
   the third goal (self-improvement) and needs a deliberate position for the first two
   (fast retrieval).

---

## 2. Proposed shape

Three planes. The voice plane is what Kairos has. The context plane is new. The memory
plane is what Kairos has, widened.

```mermaid
flowchart TD
    subgraph CLIENTS ["Clients"]
        WEB["Web page - exists"]
        MAC["Mac menu-bar client with global hotkey - new"]
        IOS["Phone - Shortcut to web first, native later"]
    end

    subgraph VOICE ["Voice plane - Pipecat agent"]
        STT["Deepgram STT"]
        DEC["Decision layer - readers, gate, bandit, playbook"]
        LLM["Fast voice model with tools"]
        TTS["ElevenLabs TTS"]
        LEDGER["Task ledger - what is running, what came back"]
        WORK["Slow workers - research and synthesis"]
    end

    subgraph CONTEXT ["Context plane - broker on the Mac, read-only"]
        FOCUS["Focus snapshot - what is in front of Dean now"]
        T1["Structured sources - Orca, transcripts, git, Claude Mem API"]
        T2["Accessibility tree"]
        T3["Screen capture plus vision"]
        POLICY["Policy - allowlists, redaction, audit log"]
    end

    subgraph MEMORY ["Memory plane"]
        TAPE[("Tape - voice turns, tool events, imported prompts")]
        DIGEST["Facts, traits, narrative"]
        KNOW["Knowledge state - new"]
        CMEM[("Claude Mem - stays separate")]
    end

    WEB --> STT
    MAC --> STT
    IOS --> STT
    STT --> DEC --> LLM --> TTS
    LLM -->|"tool calls"| POLICY
    POLICY --> T1
    POLICY --> T2
    POLICY --> T3
    FOCUS --> DEC
    LLM --> LEDGER --> WORK
    WORK -->|"result"| LLM
    LLM --> TAPE
    T1 --> CMEM
    TAPE -->|"scheduled derivation"| DIGEST
    TAPE -->|"scheduled derivation"| KNOW
    CMEM -->|"prompts imported as tape"| TAPE
    DIGEST --> DEC
    KNOW --> DEC
```

The **context broker** is a small service on the Mac that exposes read-only tools over
Dean's workspace. A **focus snapshot** is its cheap, always-fresh summary of what is in
front of him. The **task ledger** is a short list in session state of work that is
still running.

---

## 3. Voice and asynchronous intelligence (handoff section A)

### 3.1 Which voice architecture

| | Cascade (today) | Speech-to-speech model | Local cascade |
| --- | --- | --- | --- |
| Naturalness | Depends on endpointing and TTS; turn-taking is the weak point today | Best: native prosody, backchannels, barge-in | Lowest |
| Speech-end to first audio | Target under 1 s, warning at 1.2 s | Typically lower | Higher on this hardware *(unverified)* |
| "Decide before generate" | Enforced: we own the turn boundary | The model owns turns and generation; server turn detection would have to be disabled and responses triggered by us | Enforced |
| Measurement fidelity | Filler words and word timings feed the prosody readers | Transcripts are a by-product; timing features weaken or vanish | Depends on the STT |
| Tools and async | Pipecat function calling, async included | Supported by the realtime APIs; less control over when results are voiced | Same as cascade |
| Privacy and cost | Four vendors see audio or text | One vendor sees everything | Nothing leaves the Mac |

**Position.** Stay with the cascade. The decision layer and the prosody features are
the parts of Kairos that are not available off the shelf, and both depend on owning the
turn boundary and the transcript. Most of the gap to ChatGPT Voice is turn-taking, and
prototype 002 already designs that. A speech-to-speech prototype stays where 002 puts
it: later, judged separately. The installed Pipecat already ships local STT, TTS, and
Ollama services and a peer-to-peer WebRTC transport, so a private mode is an option
rather than a rewrite.

### 3.2 Continuing the conversation while work happens

Pipecat 1.6.0, as installed, supports this directly. A tool registered with
`cancel_on_interruption=False` is asynchronous: the conversation is not held, a late
result is injected and triggers a new inference, and the handler can send intermediate
updates before the final one. What Kairos has to add is policy.

| Tool class | Examples | Behavior |
| --- | --- | --- |
| Instant, under 50 ms | Focus snapshot, Claude Mem recent context (14 ms, one sample) | Not a tool call; injected into the turn up front |
| Quick, about 1 s | Claude Mem search (1.0 s, one sample), reading an Orca terminal | Synchronous call with a short spoken acknowledgment |
| Slow, seconds to minutes | Web research, cross-source synthesis, vision | Asynchronous; entered in the task ledger; a stronger model does the work |

- **Two speeds.** The voice model stays small and fast. Slow work runs in workers with
  a stronger model and returns a result written for speech.
- **Task ledger.** Each running task has an id, a one-line description, a status, and
  a start time, rendered into the prompt. That is what lets Kairos answer "how is that
  search going", attribute a late result to the right request, and cancel by voice.
- **A third decision point.** Prototype 002 adds `decision_kind` with `utterance` and
  `silence_checkpoint`. Add `async_result`: when a result lands, the decision layer
  installs a neutral reporting playbook before inference runs, and writes a trace row.
  **The result is always reported directly; no move is drawn for it** (decided
  2026-11-24). This closes finding 4.
- **The wait is where the behavioral choice goes.** A fourth kind, `while_waiting`,
  covers the time between starting a slow lookup and its result (decided 2026-11-24).
  The default is a short acknowledgment. When the question matches something he asked
  before (`prior_exposure`, section 7.4), Kairos may instead ask what he remembers
  while the search runs. The answer still arrives when it is ready, whether or not he
  replied, so nothing is withheld and no time is added. Quick lookups of about a
  second have no wait to use, so this applies to slow ones only.
- **Tool events on the tape.** One row per tool call: which trace, which tool, which
  source and tier, a pointer to the result, latency. This closes finding 5 and is what
  later lets a knowledge claim click through to its evidence.
- **Context as a reader tier.** The divergence chain today is evidence, then facts,
  then traits. Add a context-conditioned run between evidence and facts, fed by the
  focus snapshot. It resolves "this" and "that session" before the gate sees the turn,
  and keeps the confidence attributable to the layer that introduced it (standing
  rule 3). This closes finding 3.

### 3.3 The same voice from Mac and phone

The agent's location is already independent of the client's: both dial out to Daily.

- **Phone, cheapest path:** the existing web page opened by an iOS Shortcut, with
  auto-connect. Expect it to stop when the screen locks *(unverified)*.
- **Phone, real path:** a small native app on Pipecat's iOS SDK (it has a Daily
  transport), exposed as an App Intent so the Action Button, a Shortcut, or Siri can
  start a session.
- **Mac:** a menu-bar app with a global hotkey. It is also the natural home of the
  context broker, because macOS grants Accessibility and Screen Recording to a specific
  app bundle; a script run from a terminal borrows the terminal's permissions.

### 3.4 What the conversation is for

Added on 2026-11-21, after the first version of this plan. Dean goes into a
conversation with an intention, and expects a different kind of response for each. Two
things are decided (section 12): the intention is **inferred, never picked from a
menu**, and **in the moment the answer wins**.

| Intention | Kairos's job | Context it needs | What it leaves on the tape |
| --- | --- | --- | --- |
| Answer me. A status check or a lookup, usually in a rush. The most frequent. | Answer, briefly | One live source, such as an Orca terminal | The tool event |
| Debrief me to the next step. What an agent did, at the level needed to run the next session. | Supply, then check the next step (section 4.4) | Git, agent transcripts, Claude Mem | What he was told, and his next-step statement |
| Let me think out loud. | Follow: stay quiet, ask only at a real fork | None beyond memory | A handoff, if he asks for one |
| Rehearse. An upcoming pitch, meeting, or conversation. | Play the counterpart | Calendar and notes on the people | Parked, see below |

Decision sparring, a recall check, and reflection over weeks were also named. They are
not designed here.

**An intention is a belief, not a mode.** It is held per session, updated every turn,
and biases the per-turn decision instead of replacing it. A ramble becomes a decision
the moment he lands on one, and a locked mode would keep Kairos quiet when he wants an
opinion. Correcting it is an ordinary sentence ("no, just tell me"), never a setting.

**Evidence, cheapest first.**

- Before he speaks: device, time of day, and the focus snapshot (an agent session that
  just finished, a terminal waiting on him). The context broker is the best evidence of
  why he opened the conversation, not only a way to answer it.
- As he speaks: a long uninterrupted turn against short questions, filler rate, speech
  rate. These features already exist per turn.
- The intention read is a reader like the others, measured around the model and never
  asked of it (standing rule 5), and it needs its own human-labeled examples first.
  His corrections are free labels.

**Time pressure is a gate input, and it defaults to "in a bind".**

- Dean's own account is that he is in a rush more often than not. Wrongly assuming a
  bind costs one missed lesson. Wrongly assuming slack costs him time he does not have.
- Under time pressure `socratic` leaves the feasible set. `clarify` stays, because a
  real fork still has to be asked about; the context reader tier (3.2) is what removes
  the false forks.
- Slack needs positive evidence: he says so, or he is thinking out loud away from the
  Mac with no agent session waiting on him.
- The gate has no such input today. Its context is stakes, `broken_commitment`,
  `has_stated_history`, and `challenge_rejected`
  ([gate.py](../api/kairos/decision/gate.py)).

**Against the constitution.** The constitution is edited by human hands only, so this
plan proposes a gate rule and leaves the wording to Dean (section 12).

- Rule 5 already forbids withholding relevant information to steer an outcome, which
  is what holding back an answer from someone in a bind would be.
- Rule 2 hands the thinking back "when the user can do the thinking". Under time
  pressure that condition is not met.
- **One existing exception stands.** On a high-stakes turn with a broken commitment,
  the rule 1 gate removes `comply`. `show_reasoning` stays feasible, so an answer is
  still reachable, but `push_back` is in the draw too. This plan does not change that.

**A misread is evidence about the read, not about Dean.** If Kairos hands the thinking
back because it misjudged the intention, his "just tell me" must not be derived into a
fact about how he takes challenge. The intention belief and the time-pressure value
are written on the trace row so that derivation can tell the two apart.

**Parked.** Rehearsal needs two things this plan does not cover: calendar and meeting
sources, and a marker on role-played turns so that derivation does not read a
simulated counterpart's challenge as Kairos's own.

---

## 4. Global application context (handoff section B)

### 4.1 The access ladder

Answer from the cheapest, most reliable tier that can answer. Climb only when it
cannot.

| Tier | Source | Needs | Good for | Limits |
| --- | --- | --- | --- | --- |
| 0. Memory | Kairos digests, Claude Mem (worker API on the Mac, Chroma Cloud off it) | Nothing | What was decided, what happened last week, anything when the Mac is off | Model-written summaries; not source of truth |
| 1. Structured | Orca terminals, agent transcripts on disk, git, other apps' CLIs and APIs, MCP servers | Nothing from macOS | Live agent state, exact text, history | Only apps that expose something |
| 2. Accessibility tree | Frontmost app, window title, focused element, visible and often off-screen text | Accessibility permission | Native apps, without scrolling | Reported to be sparse in Electron apps (Orca is one) *(unverified here)* |
| 3. Capture plus vision | Any pixels | Screen Recording permission | Everything else | Reported 1 to 3 s against roughly 100 ms for tier 2, and costly per look *(vendor claim)* |
| 4. Navigate | Scroll, raise a window, select an open tab | Tiers 2 or 3 | Content not currently shown | Side effects; see 4.3 |

The scenarios in the handoff land as follows.

| Scenario | Tier that answers it |
| --- | --- |
| What is happening in Orca across Claude and Codex | 1: `orca terminal list` and `read --screen`, plus transcripts. No screen reading. |
| What did we decide about X in a project | 0: Claude Mem, with tier 1 git or transcripts to verify |
| The same, from the phone, away from the Mac | 0 always; 1 through the broker when the Mac is awake |
| Something visible in an app with no interface | 2, then 3 |
| Conversations inside the ChatGPT app | Not investigated; assume 2 or 3 |

### 4.2 Knowing what a question is about

- **Focus snapshot.** Frontmost app and window title, the active Orca worktree and
  terminal, and what changed in the last few minutes (repositories with new commits,
  agent sessions with new output). Taken at session start and refreshed on change. It
  feeds the system prompt, the new reader tier, and the intention read (section 3.4).
- **Project registry.** One small table mapping a project to its repository paths, its
  Claude Mem labels, and its Orca worktrees. The labels in Claude Mem are inconsistent
  today (different capitalizations of one project, version numbers used as project
  names), so "which project" cannot be read off any single source.
- **Defaults.** At the Mac, an unqualified question means the focused thing. From the
  phone, it means the most recently active thing. When that is still ambiguous, asking
  is correct, and it is the `clarify` move the bandit already has.
- **Say where it came from.** Every context answer names its source and its age ("from
  the terminal, as of a minute ago", "from a session summary on Tuesday"). Tier 0
  answers are summaries and should sound like it.

### 4.3 Observe, navigate, modify

| Class | Definition | Examples | Policy |
| --- | --- | --- | --- |
| Observe | No effect on any application's state | Reading files, read-only CLI verbs, Accessibility attribute reads, screenshots | Allowed within the allowlists |
| Navigate | Changes view state only: what is shown, not what exists | Scrolling, raising a window, selecting a tab that is already open | Off by default; per-app; only when Dean is not at the Mac or asks for it; restore the view afterward |
| Modify | Changes data or sends anything | Typing, clicking a control, writing a file, `orca terminal send` | Not implemented. No code path. |

Two things make navigation less innocent than it looks. First, **it has side effects**:
opening a channel or message marks it read, bringing a window forward steals focus,
and scrolling triggers network loads. Second, **a click is the gateway to
modification**: the same event that opens a conversation also presses Send. So the
first version of navigation is scroll and raise only, with no clicks, and
click-to-navigate is a later, per-app decision with named targets.

Enforcement is structural, not behavioral. The broker has no function that types or
clicks, CLI adapters carry a verb allowlist (`list`, `show`, `read`, `search`), and
Orca is never started with `--grant-desktop-control`.

### 4.4 The debrief

The second most common use (section 3.4): Dean talks over what an agent worked on, so
that his understanding is good enough to run the next session and he knows what to do
next.

- **What happened comes from tier 1.** Git log and diffs, and the agent transcript.
  Claude Mem's summaries supply the why and the decisions, labeled as summaries. A
  claim about what an agent did is checked against git or the transcript before it is
  spoken, because a debrief built on Claude Mem alone is a summary of summaries.
- **Shape.** What changed, what that means for the next step, and what is unresolved
  or unverified. Spoken, so three things at most before he steers.
- **"Dumb it down" needs a baseline.** Simplifying for Dean specifically means knowing
  what he already understands, which is the knowledge state in section 7. Until that
  exists the debrief simplifies generically, as any assistant would.
- **It ends with his next instruction.** He says, in his own words, what he would tell
  the agent next. Kairos checks that against what happened and flags only what is
  wrong or missing. He needs that prompt anyway, so the retrieval practice costs no
  extra time.
- **Still read-only.** Kairos speaks or shows the checked instruction. It does not
  send it; `orca terminal send` stays outside the allowlist.

### 4.5 From a vague question to the right project

Added on 2026-11-29. Dean's questions will often not name a project. They name a
person, a day, or "that thing". Every project on the Mac is in scope (decision 4), so
picking the right one is Kairos's job, and Dean wants the picking to adapt to him.

- **Anchors, not project names.** The registry (section 4.2) gets a second table:
  entities that point at projects. People come first (a colleague's name means one
  project), then features and recurring nouns. A time anchor ("yesterday", "this
  morning") means no single project: gather that window's work across all of them.
  Spike S3 found that neither memory path parses time phrases, so the resolver does.
- **Seeded by Dean, then learned.** He gave the first person-to-project mappings by
  hand. They stay outside git, because they name real people and this repository may
  become public. After that, entities come from the sources and from his corrections.
- **Three ways to act on a read, chosen by its margin.** Guess, and name the project in
  the answer. Read both candidates when the reads are cheap. Ask. Naming the project
  makes a wrong guess cost one short correction.
- **Two things learn, from the same events.**
  - *Knowing.* A correction adds or re-weights an entity mapping. It applies at once
    within the session; the durable registry is re-derived from the tape (standing
    rule 4).
  - *Asking sooner or later.* One threshold on the margin, below which Kairos asks. It
    starts from arithmetic (an ask costs one round trip; a wrong guess costs the wrong
    answer plus a correction) and moves with outcomes.

  As the resolver improves, guessing earns more and the threshold falls on its own.
  That is "whichever leads to higher reward" without choosing between the two by hand.
- **Reward is time to an answer he does not correct.** Measured on the tape, from the
  end of his question to the end of the first answer that draws no correction. An ask
  adds a round trip; a wrong guess adds more. Impatience counts as behavior (cutting
  off a clarifying question, a clipped reply, a repeat), never as the model's opinion
  of his mood (standing rule 5).
- **What is missing today.**
  1. The bandit has no feature for how sure the project read is, so it could only
     learn to ask more or less overall.
  2. There is no detector for a correction.
  3. Nothing learns yet. `record_outcome` exists, and no live path or scheduled job
     calls it (N16 and N17 are not built). Until the night shift runs, the threshold
     is a configured constant and only the resolver adapts.
- **Few examples.** Ambiguous questions will number tens a week. One threshold with a
  strong prior can learn from that; a new feature across six arms cannot, yet.
- **People are thin in G2's sources.** A person appears only where Dean typed the name
  to an agent. What that person said in chat, meetings or mail is out of reach until
  one of those becomes a source.

The resolver and the entity table are G3's work. The threshold's learning waits on
G13.

---

## 5. Remote Mac observation (handoff section C)

| | A. Cloud agent, Mac broker dials out | B. Agent on the Mac mini | C. Fully local |
| --- | --- | --- | --- |
| How the phone reaches it | Same Railway API and Daily room as today | Railway mints the room; a worker on the Mac joins it | LAN or a private network only |
| How the agent reaches context | Broker holds an outbound WebSocket to the API; tool calls are relayed | In-process function calls | In-process |
| Mac asleep | Voice and tier 0 still work | Nothing works | Nothing works |
| Change to Kairos | New broker endpoint and relay | A different session runner, which the manager already allows | New transport, local models |
| What leaves the Mac | Filtered context, to the API and the model provider | Filtered context, to the model provider | Nothing |

**Position.** A as the default, because it keeps what is deployed, works from the phone
with no VPN and no open port, and degrades to memory-only instead of failing. Define
the broker as a network service from the first line so that B and C remain deployment
choices. Phase A below needs no decision: run the API locally with the broker
in-process.

What remote observation requires beyond that:

- **A logged-in, awake session.** Capture and Accessibility need a GUI session. What a
  headless or locked Mac mini returns on macOS 27 is *(unverified)* and is spike S5.
  Keeping the Mac unlocked for this is a security trade, not a detail.
- **Permissions.** Accessibility and Screen Recording for the broker's app bundle,
  possibly Automation per app. The home-directory sources in tier 1 need none.
- **A device identity.** The broker authenticates with a device-bound token, accepts
  only named read-only tools (never a shell string), and logs every observation with
  what was read and for which session.
- **An indicator.** When the Mac is being observed remotely, the Mac shows it.

---

## 6. Unifying memory (handoff section E)

**Position: federate for answers, import for evidence.**

| Horizon | Owner | Reached at talk time by | Changes by |
| --- | --- | --- | --- |
| Working context, minutes to days | Nobody; it is live state | Broker tools and the focus snapshot | Not stored, except as tool events on the tape |
| Project knowledge, weeks to months | Claude Mem | A search tool, verified against tier 1 when it matters | Claude Mem's own pipeline |
| Personal model, months to years | Kairos | The memory block and narrative, as today | Scheduled re-derivation from the tape |
| Knowledge state, months to years | Kairos (new, section 7) | A per-turn lookup that sets a gate input | Scheduled re-derivation from the tape |

Why not one store. Claude Mem's observations are summaries written by other models
(the store records which per row: hosted models for most, a local 9B model for some).
Folding them into Kairos facts would be summarizing a summary, which standing rule 4
forbids, and it would couple Kairos to a store whose schema is still being migrated.
Queried live, they are useful and correctly labeled as secondary.

What is worth importing is the part that is *not* a summary: the **verbatim prompts**.

- Import `user_prompts` as tape rows with a `source` (claude, codex, cursor) next to
  the existing voice rows. Rows carry stable origin ids and content hashes, so the
  import can be idempotent and append-only.
- `source` is a new dimension, not a fourth precision channel. A typed prompt is still
  *stated*; what he did next is still *behavioral*.
- Do not mix embedding spaces. Kairos uses `bge-small-en-v1.5`; the Chroma mirror uses
  Chroma's default model. Both are 384-dimensional and not comparable. Re-embed on
  import.
- Typed prompts need their own extraction prompt and their own labeled eval set. The
  current one is written for voice turns with moves and signals.

How to keep improving without losing history. Rule 4 already protects history: nothing
is edited, everything re-derives. What breaks is cost (finding 6). The fix that keeps
the rule's intent is a **per-chunk extraction cache keyed by content hash**: a chunk of
immutable tape is extracted once, and the merge, traits, and narrative still re-run
over all cached extractions every night. Nothing is ever derived from a previous
digest.

---

## 7. Longitudinal insight into cognition (handoff section F)

### 7.1 Recognizing a question asked before

```mermaid
flowchart TD
    TAPE[("Tape - voice turns and imported prompts")] --> PROBE["Probe extraction - is this information-seeking, and about what"]
    PROBE --> LINK["Re-ask linking - nearest earlier probes beyond a time gap"]
    LINK --> CLASS["Classification of each pair"]
    CLASS --> ITEM["Knowledge items - concept, first learned, re-asks, last shown"]
    ITEM --> MIRROR["Mirror cards with both tape excerpts"]
    ITEM --> GATE["prior_exposure at talk time"]
    GATE --> MOVE["Answer, and say it came up before"]
    ITEM --> LATER["Recall check later - recurring items only, when there is slack"]
    MOVE --> TAPE
    LATER --> TAPE
    MIRROR -->|"confirm, contest, annotate"| ITEM
```

A **probe** is one information-seeking question. Most prompts to coding agents are
instructions ("fix the test"), not probes, so the first step is a filter. Linking is
embedding similarity against earlier probes more than a few days old, which is the same
machinery as the fact merge.

A linked pair is not yet a recall gap. It is one of five things:

| Class | What it looks like | What it means |
| --- | --- | --- |
| Recall gap | Same question, same level, no reference to the earlier answer, a gap long enough to forget | The thing did not stick |
| Deepening | The new question builds on the old answer or asks why instead of what | Learning, not forgetting |
| Verification | Asked again soon, often in a different tool | Checking the model, not himself |
| Context re-establishment | Re-explaining background to a fresh agent session | The tool's amnesia, not Dean's |
| Operational lookup | Syntax, flags, things not worth memorizing | Nothing, unless Dean says it matters |

The classifier is a structured-output call, and it will be noisy. So every claim is a
hypothesis with both excerpts attached, the Mirror lets Dean confirm, contest, or
annotate it ("not worth memorizing" becomes an exception), and nothing is asserted in
conversation on one unconfirmed pair. Human-labeled pairs come first, before any
pipeline (spike S6).

### 7.2 Articulation and understanding

| Signal | Exists today | Notes |
| --- | --- | --- |
| Filler rate, speech rate, response latency, as z-scores against Dean's own baselines | Yes, per voice turn | In `raw_features`; never aggregated over time |
| Interpretation scatter (`u_evidence`) | Yes, per voice turn | How many distinct ways a model can read the utterance with no memory. Built as an uncertainty measure; it is also the most direct measure of how clearly something was said |
| `rephrase` | Yes, within a session | Restating the previous turn |
| Mid-turn pauses, completion confidence, terminal pitch and loudness | Designed in prototype 002 | Needs hands-free mode |
| Restating after an agent misunderstood; clarifying rounds before an agent could act | No | Derivable from agent transcripts |

### 7.3 What "improving" would mean

- **Metrics are versioned and recomputed from the tape.** When a definition changes,
  the whole history is recomputed under the new one, so a trend never compares two
  different measurements.
- **Baselines are per person and per topic.** Explaining a new domain is harder than a
  familiar one; a raw trend would mostly track what he worked on.
- **Regime changes reset baselines.** Prototype 002 already says this about the move
  from push-to-talk to open mic.
- **No claim below a minimum of evidence.** The trait layer already refuses to re-base
  on fewer than three recent observations; the same rule applies here. With the current
  voice volume, speech trends start with wide intervals and should say so.
- **The claims are limited to what the tape can show.** Three measures follow from how
  Dean actually uses this (section 3.4): fewer repeat questions per topic, shorter
  debriefs on a project he keeps returning to, and next-step statements that need fewer
  corrections (section 4.4). "A better thinker in general" is not something this
  system could demonstrate, and it should not say so.

### 7.4 How it changes conversations and memory

- **Memory.** Knowledge items are a new derived layer with the same rules as facts:
  channel-split precision, tape click-through, replace on re-derivation, Mirror edits
  replayed.
- **Conversation.** When a live question matches an earlier probe, retrieval attaches
  the date and the earlier answer, and the gate receives `prior_exposure`, in the same
  way it receives `broken_commitment` today. **A repeat question is always answered**,
  noting that it came up before (decided 2026-11-21; the first version of this plan
  let the bandit choose between answering and asking what he remembers, which could
  withhold an answer from someone in a bind).
- **Recall goes into slack, not into the question.** Asking what he remembers first
  (`socratic`) needs three things together: prior exposure, a recurrence count above a
  configured threshold, and no time pressure (section 3.4). Something asked once is not
  worth his time. Something asked four times is where being told is not sticking, and
  fixing it saves the fifth ask. Two other routes need no slack at all: the
  next-instruction step at the end of a debrief (section 4.4), and the wait during a
  slow lookup (`while_waiting`, section 3.2), where a recall prompt fills time he
  would spend waiting anyway. Whether the wait-time prompt also needs the recurrence
  threshold, or fires on any prior exposure, is open (section 12).
- **Nothing new has to be logged for this.** The tape already stores every answer, and
  tool events add what was looked up, so "told this on that date" is derived, not
  recorded separately (standing rule 4).
- **The constitution already covers it.** Rule 3 requires a challenge to be grounded in
  the record; a dated earlier question is that grounding. Rule 2 hands the thinking
  back when he can do the thinking, which is the reason to do it when there is slack.
  Rule 5 means "just tell me" closes the matter, and that he should rarely have to say
  it. Rule 1 means no progress report says he is improving unless the tape shows it.
- **This is where finding 7 resolves.** The answer and the lesson are separated in
  time instead of competing for the same turn. Lookups still go through the decision
  layer, because that layer is what measures time pressure and intention and writes
  the trace. On a rushed lookup its job is to get out of the way, so the latency it
  adds matters more than the first version of this plan allowed (spike S8, decision 2).

---

## 8. Boundaries and tradeoffs (handoff section G)

**Latency.** The speech path keeps its budget only if context is fetched before the
turn (focus snapshot), in parallel with the speculative read, or asynchronously.
Nothing in tier 3 belongs on the speech path.

**Reliability.** Each source reports health and freshness. A failed source degrades the
answer down the ladder and says so; it never produces a confident answer from stale
memory. Orca's search index is the first example: it was disabled on 2026-11-21 and
enabled three days later, so the adapter has to detect `unavailable` rather than
report "nothing found".

**Privacy.** Today audio goes to Daily and Deepgram, text to the model provider through
OpenRouter, replies to ElevenLabs, the tape to Railway, and Claude Mem to Chroma Cloud.
Screen and terminal context would join the text going to the model provider. Terminals
show secrets, and work projects can involve other people's data. Controls: per-app
and per-path allowlists, secret redaction in the broker before anything leaves, a
private mode, no stored screenshots by default (keep extracted text and a hash), and
the audit log.

**Read-only is not the same as safe.** Observed content (a web page, terminal output,
an agent transcript) is untrusted text placed in front of a model that also holds
private context and can call a web-research tool. That is the full set of conditions
for injected text to exfiltrate data through a search query. Mitigations: observed
content is always framed as data, research queries are built from Dean's utterance and
never from observed content, and the research worker does not receive private context
unless he asked for that combination.

**Observation versus control.** Section 4.3. The boundary is the absence of code, plus
allowlists.

**Local versus remote.** Section 5. The broker must be local; everything else is a
choice.

**Cost.** Not measured. Three multipliers are known from the code: reader calls on
every turn (several paraphrases per memory tier, plus a stakes call, plus re-reads
under prototype 002), vision calls per look in tier 3, and the nightly extraction once
prompts are imported. Per-call tokens and latency should be logged before any of this
is scaled; the project rules already require it.

**Extensibility.** One source interface: an id, the tiers it supports, tool schemas
defined in Pydantic, a health check, and an optional contribution to the focus
snapshot. Pipecat ships an MCP client, so a source that already has an MCP server needs
no adapter, and the broker can expose its own tools over MCP so that Claude Code and
Codex see the same context Kairos does. Whether MCP or a plain WebSocket carries the
reverse connection in topology A is open.

**Open source.** The repository is private on GitHub today, with an MIT license file.
The code can be open while the voice path depends on four paid services; the local
services Pipecat ships are the route to a version anyone can run.

---

## 9. What was not verified

- Production tape volume. Only the local dev database was counted.
- Any behavior on macOS 27: permission re-prompt cadence, capture while locked or
  headless.
- Accessibility-tree coverage in the apps Dean uses. The Electron claim and the
  100 ms versus 1 to 3 s figures come from developer write-ups.
- How a late async result interacts with `DecisionProcessor`'s held frame. The Pipecat
  behavior is documented; it was not run against Kairos.
- Why Claude Mem stores many prompts twice, months apart, and whether the import in
  section 6 would inherit the duplicates.
- Why the Chroma mirror returned July records for questions about November Kairos
  sessions.
- Why Orca's index holds 61 of 313 Claude transcript files (the 252 subagent
  transcripts are absent) and searchable records for 109 of 190 Codex entries.
- Why Claude Mem has Codex sessions while its Codex transcript-ingestion setting is
  off, and why Cursor sessions stop on 2026-10-08.
- Whether the ChatGPT desktop app exposes anything readable.
- Latency figures are single samples.
- Whether the current Clicky app is closed source.
- Whether Dean's conversations actually fall into the intentions in section 3.4. They
  come from his own description. Claude Mem's prompts are typed instructions to coding
  agents; the freeform thinking happens in voice tools that were not inspected.
- How a "just tell me" after a `socratic` turn is recorded and derived today.

---

## 10. Spikes

Each is small, and each retires one uncertainty before anything is built on it.

| Id | Question | How | Decides |
| --- | --- | --- | --- |
| S1 | Does a late tool result run inference on a stale playbook, and where can a decision be inserted? | One async tool in a local session, with the decision layer slowed | The design of `async_result` |
| S2 | Can Orca alone answer "what is this agent doing"? | `terminal read --screen` on live terminals; enable the search index and retest | How much of the flagship scenario tier 1 covers |
| S3 | Is Claude Mem good enough to answer project questions by voice? | 20 real questions through the worker API and through Chroma Cloud; score relevance and latency | Whether tier 0 needs a re-ranker or a project brief |
| S4 | Which of Dean's apps have a usable Accessibility tree? | Dump the tree for each | Which apps need tier 3 |
| S5 | What does capture return on a locked or headless Mac mini? | Try it | Whether remote screen reading is viable at all |
| S6 | Is there a recall-gap signal in the prompts that already exist? | Embed the 10,137 prompts, pair near-duplicates more than three days apart, hand-label 50 pairs into the five classes | Whether section 7 is worth building, and the first eval set |
| S7 | Does a Shortcut-launched web session survive a locked phone? | Try it | Whether the native iOS client is needed early |
| S8 | How much does the decision layer add to a plain lookup? | Time 20 status questions with the readers on and off | Decision 2: cheaper readers, or a fast path |

S6 is the cheapest high-value one: it runs offline, today, on data that already exists.

### 10.1 Status on 2026-11-24

| Id | Status | What is left |
| --- | --- | --- |
| S1 | **Done** | Three design gaps to cover, listed below |
| S2 | **Done** | Nothing |
| S3 | Run, not scored | Dean scores the 20 answers. The mechanics already show neither path is usable as it is |
| S4 | Open | Not needed until Phase D |
| S5 | Open | Not needed until Phase D |
| S6 | **Done** | Weak signal in typed prompts. Section 7 stays last, and starts with the cheap version below |
| S7 | Open | Not needed until Phase C |
| S8 | **Done** | Nothing. Decision 2 was made on 2026-11-29 |

**S2 results** (run by Codex through the Orca CLI, read-only):

- **Status check: yes, from Orca alone.** Eight terminals were read in 0.10 to 0.26 s
  each. Agent, current task, and state were identifiable on every screen.
- **Working or waiting: yes.** Codex 0.170.0 shows `Working (29s, esc to interrupt)`
  while active. Its input prompt stays visible during work, so a visible prompt does
  not mean idle: check for the working marker first, match it loosely because the text
  can change between versions, and say "unclear" when neither is recognisable.
- **Did it finish, and what happened: not from the screen.** Two of three idle Claude
  sessions had an unclear outcome because the final reply had scrolled away, and a
  reported commit or merge cannot be confirmed from a screen. The debrief needs
  transcripts and git, as section 4.4 says.
- **Search finds the session, not the answer.** It is a keyword match: one of three
  topic queries matched a single unrelated word.
- **The index covers sessions started outside Orca.** It indexes the Claude, Codex,
  Cursor, and OpenCode transcript folders directly. Nine of ten sampled sessions were
  found, including desktop-app sessions for both agents.
- **Forked sessions share messages.** The one miss was a message returned under a
  fork's session id instead of the original's. A fork and its original have to be
  treated as one conversation.
- **No secrets were visible**, on one sample of eight mostly idle screens. Redaction
  is still required.

- **Claude Code's markers** (added later on 2026-11-24). Working: a spinner line such
  as `Concocting… (27s · 2.6k tokens · thinking)` and `esc to interrupt` in the
  footer. Finished: `Cogitated for 3m 0s · done 6:26 PM`. The empty `❯` prompt is
  visible while it works, as with Codex. **`esc to interrupt` is the one marker both
  agents share.** A pane scrolled back from the bottom cannot be judged and should be
  reported as unclear.

**S1 results** (a throwaway async tool behind `SPIKE_ASYNC_TOOL`, two live sessions):

- **Finding 4 is confirmed.** A late result was answered under whichever turn came
  last, which was not the turn that asked for the lookup.
- **The reporting instruction goes in the tool handler,** after the work finishes and
  before the result is handed back. Installed there, the reply was one plain sentence.
  The `async_result` decision and its trace row belong in the same place.
- **A result never interrupts.** It queues behind audio already being spoken, so it
  waited 64 s in one run. Anything Kairos says while waiting must be short.
- **Gap 1: if the microphone is open when the result lands, the result gets no reply
  of its own.** It rides along with Dean's next turn, under that turn's instruction.
  This is exactly the `while_waiting` case, where his attempt at recall is that next
  turn. So when a result is pending, the turn that follows needs its own playbook:
  confirm or correct what he recalled against the result.
- **Gap 2: the reporting instruction stays installed** until the next turn replaces
  it.
- **Gap 3: Kairos says nothing when a lookup starts.** The acknowledgment in
  section 3.2 has to be spoken deliberately.

**S8 results** (20 status questions, three cold runs each):

- **The decision layer adds about 1.0 s at the median and 2.0 s at worst.** The
  readers are all of it: four parallel calls of 700 to 930 ms each, and the turn waits
  for the slowest. Everything else totals about 3 ms.
- **The 2.0 s worst case is the reader timeout,** after which the turn falls back to
  defaults. One question hit it on most runs.
- **Live turns hide part of this,** because the readers start while he is still
  speaking. A short question hides the least.
- **Consequence.** Start the lookup at the same moment as the readers, so the second
  overlaps work the turn needs anyway. An Orca read takes 0.1 to 0.26 s, so the
  readers remain the wait on a status question. A status question does not answer
  before they finish: decision 2 was made on 2026-11-29 (section 12).

**S3 results** (20 questions through both paths; relevance not yet scored by Dean):

- **Speed is fine.** The worker API took about 400 ms; a warm Chroma query, 137 ms.
- **The worker API returns the newest close-ish match, not the closest.** It drops
  anything over 90 days old, re-sorts by date, and its default output lists the oldest
  first. Its top result picked up records written minutes earlier by unrelated
  sessions.
- **The Chroma mirror returns the closest match, which is often the question and not
  the decision.** Many top results were the session's opening request. For three
  Kairos questions it returned prompts from July.
- **The two paths disagreed on all 20.**
- **"Last week" is ignored by both.** Time phrases are treated as search text.
- **Some records carry a version number as their project,** as section 4.2 already
  noted.
- **Consequence.** Tier 0 needs its own ranking: nearest matches first, then prefer
  recent ones among those, prefer summaries and decisions over raw prompts, parse time
  phrases into a date filter, and resolve the project through the registry.

**S6 result** (script `api/scripts/find_reasks.py`, 50 pairs):

- **All 50 pairs are byte-identical text, and 39 share a session id.** They are the
  same prompt stored twice, mostly once in July and once in September, not a question
  asked again.
- **Claude Mem's prompt table is heavily duplicated:** 10,316 rows on 2026-11-24, but
  4,542 distinct texts. The "10,137 prompts" in findings 2 and 6 overstates the
  evidence by more than half.
- **The script was fixed and rerun** (duplicate rows collapsed, copied sessions
  dropped, pairs required to span two sessions). That left 3,843 distinct prompts, of
  which 1,181 look like questions, and 49 pairs.
- **About 5 of the 49 pairs are real repeat questions.** 30 are still duplicates, from
  a second import of Cursor chats under the project label `cursor-chats` (4,878 rows
  in 325 sessions). About 14 are similar wording about different things ("what did you
  remove", "what about for this file").
- **The real repeats are all operational lookups:** how to set `PYTHONPATH`, how to run
  the backend, what to do with an API key. No clear case of a concept relearned.
- **Wording similarity is the wrong method for typed prompts.** Most are short and
  depend on what was on screen. Linking repeats needs the session's topic, not only
  the sentence.
- **Dean's own wording is the better signal.** "Again", "remind me", and "what was
  the" matched 18 of the 1,181 questions, about 10 of them real, with no model at all.
- **Consequence.** The evidence for section 7 in typed prompts is thin, at roughly 1%
  of questions. That does not rule it out for voice, where questions are longer and
  more conceptual, but there is no voice data to check. Section 7 stays last. Its
  first version should be the cheap one: notice when he says "again" or "remind me",
  and treat that as `prior_exposure` without any pair-matching pipeline.

**What to do next:** Dean scores S3. Phase A started on 2026-11-29 with G1: its two
gating spikes (S1, S2) are done and decision 2 is made.

### 10.2 G1 as built (2026-11-29)

Code: `api/kairos/agent/tools.py`, `lookups.py`, `dev_tools.py`, and
`decide_async_result` in `api/kairos/decision/orchestrator.py`. The S1 spike is removed.

- **Three paths.** Up front (alongside the readers), quick (the reply waits), slow (the
  conversation carries on). Section 3.2's table, with "instant" generalised to any read
  a tool can choose from the words alone.
- **`async_result` is decided where the inference is triggered, not in the tool
  handler.** S1 put the reporting instruction in the handler. As built, a processor
  after the model installs it immediately ahead of the context frame that triggers the
  report. Installed in the handler it would sit in force for the up to 64 s a result
  waits behind speech, and a turn in between would replace it.
- **Gap 1.** A result that lands while Dean is speaking has no decision of its own. The
  turn that follows carries it, under an added instruction to give the result and to
  confirm or correct any guess. No `async_result` row is written for it.
- **Gap 2.** After the report is generated the turn's instruction is put back.
- **Gap 3.** A fixed line is spoken when a lookup starts. It is not a decision and has
  no trace row: `while_waiting` is not built, because its one real choice (recall
  prompt or acknowledgment) needs `prior_exposure` and decision 14.
- **Only fake tools exist.** `TOOLS_DEV` offers two that return fixed sentences. Real
  sources are G2.
- **Checked offline, then live on 2026-11-29.** Offline, every path was driven through
  the real aggregators with a fake model. Live, by voice with the dev tools: the up-front
  read took 201 ms; the quick lookup was acknowledged and answered in the same turn; the
  slow one was acknowledged, landed 20 s later, was reported unprompted on its own
  `async_result` row, and the turn's instruction was put back. Not yet tried live: a
  result landing while the mic is open (gap 1).
- **The first live try exposed a tool-design rule.** A required argument the person did
  not say ("run the quick test lookup") made the model ask for it instead of calling the
  tool. Real tools in G2 should require only what Dean will actually say.
- **Found on the way: the turn's playbook reaches the model before the turn's inference
  by a margin, not by construction.** The instruction is an ordinary frame and the
  turn-end is a system frame that overtakes it. It arrives first today because the
  trace write (6 to 23 ms in the S1 logs) happens between the two. With an instant
  write the reply runs on the previous turn's playbook. This predates G1. **Fixed on
  2026-11-29:** the decision processor now queues the instruction on the model service
  itself, so it is ahead of the turn's inference by construction. Checked offline with
  instant trace writes, and ran in the live session above.

### 10.3 G2 and G3 as built (2026-11-29)

Code: the new `api/kairos/context/` package, adapted into tools by
`api/kairos/agent/workspace_tools.py`.

**G2, the sources.**

- **Three tools, not four.** `agent_status` (Orca terminals), `recent_work` (git plus
  Claude Code and Codex transcripts), `search_memory` (Claude Mem). Git and transcripts
  are one tool because every question that wants one wants the other.
- **Read-only is structural.** One runner executes commands. Only `orca terminal list`,
  `orca terminal read`, `orca worktree list`, `git log` and `git status` pass, with
  arguments of fixed shapes. Claude Mem's store is opened read-only.
- **Claude Mem is read from SQLite, not through its worker or Chroma.** S3 found both
  of those rank badly for a spoken question. Ranking here: full-text match, a relevance
  floor, then nearness, kind (decisions and summaries first) and recency. Raw prompts
  are left out. It is keyword matching, not meaning: no embeddings yet.
- **Redaction is by pattern.** Vendor key shapes, secret-named assignments, bearer
  tokens, URL credentials, and long opaque runs. It errs toward removing too much.
- **Every source read took under half a second** on this Mac: a status lookup about
  0.3 s for six terminals, recent work under 0.1 s, a memory search about 20 ms.
- **In-process only.** The sources exist on the Mac, so this is off on Railway until the
  broker's reverse connection (G7).

**G3, the project read.**

- **A deterministic resolver** (section 4.5): named, person, keyword, carry-over,
  activity. It acts on one project when the lead is clear, reads two when it is close,
  and covers everything when nothing stands out or only a time is named. It does not
  ask: asking is still the `clarify` move's job.
- **The registry file is outside git** (decision 15's recommended option, taken without
  asking), seeded with Dean's person-to-project mappings.
- **The focus snapshot is terminal activity only.** No frontmost app or window title:
  that needs a macOS permission, and Phase A takes none.
- **The context reader tier is in**, between evidence and facts. Its features and
  `project_confidence` go on the trace but not into the bandit's feature map, whose
  dimension is fixed by the stored posteriors.
- **Up-front reads fire on narrow phrase patterns.** They will miss many phrasings; the
  tool call is the fallback.

**Not done.** No correction detector, no learning of the threshold (section 4.5), no
Cursor or OpenCode transcripts, no people beyond where Dean typed their names.
Records that Claude Mem labels with a version number are left out when a project is in
scope. Checked offline through the full pipeline with the real sources and a fake
model; not yet tried by voice.

---

## 11. Phases

```mermaid
graph TD
    subgraph PA ["Phase A - Context without screens"]
        G1["G1 Tools on the speech path, async policy, decision kinds"]
        G2["G2 Context broker v0 in-process - Claude Mem, Orca, transcripts, git"]
        G3["G3 Focus snapshot, project registry, context reader tier"]
        G4["G4 Tool events on the tape"]
        G18["G18 Time-pressure gate input, defaulting to in a bind"]
        G19["G19 Debrief flow ending in the next instruction"]
    end

    subgraph PB ["Phase B - Conversation quality"]
        G5["G5 Prototype 002 - hands-free, silence as a move"]
        G6["G6 Task ledger and slow workers"]
        G20["G20 Intention reader with labeled examples"]
    end

    subgraph PC ["Phase C - Global reach"]
        G7["G7 Broker reverse connection, device identity, audit log"]
        G8["G8 Mac menu-bar client with hotkey"]
        G9["G9 Phone - Shortcut first, native later"]
    end

    subgraph PD ["Phase D - Screens"]
        G10["G10 Accessibility-tree source"]
        G11["G11 Capture plus vision fallback"]
        G12["G12 Navigation under policy"]
    end

    subgraph PE ["Phase E - Memory"]
        G13["G13 Scheduled derivation - the digest half of N17"]
        G14["G14 Prompt import and per-chunk extraction cache"]
    end

    subgraph PF ["Phase F - Cognition"]
        G15["G15 Probes, re-ask linking, labeled evals"]
        G16["G16 Knowledge items and Mirror cards"]
        G17["G17 prior_exposure gate input and articulation trends"]
    end

    G1 --> G2
    G1 --> G4
    G2 --> G3
    G1 --> G6
    G2 --> G7
    G7 --> G8
    G7 --> G9
    G8 --> G10
    G10 --> G11
    G11 --> G12
    G13 --> G14
    G14 --> G15
    G15 --> G16
    G16 --> G17
    G4 --> G16
    G1 --> G18
    G2 --> G19
    G3 --> G20
    G18 --> G20
    G18 --> G17
```

Milestones:

- **A — It answers from context.** From the browser, ask what the agent in a named Orca
  worktree is doing and what was decided about a topic last week. The answer is correct
  and names its source and age. Then ask to be caught up on what an agent did in a
  named worktree since yesterday: the debrief names its sources, and ends with Dean
  stating the next instruction and Kairos flagging what he missed. No turn in either
  test withholds an answer.
- **C — From anywhere.** The same questions from the phone, away from the Mac.
- **F — It notices.** The Mirror shows a re-asked topic with both excerpts, and
  confirming it changes how Kairos handles that topic next time.

Phases A and E do not depend on each other and neither needs a macOS permission or a
native app. Phase A addresses the first pain in the handoff (finding things) at the
lowest risk, and it covers both of Dean's most common uses: being answered and being
debriefed. Answer-first needs no inference in Phase A, because time pressure simply
defaults to on; reading intention and slack comes with G20. Phase F is blocked on E,
and E is blocked on the schedule that MVP-PLAN already calls N17.

---

## 12. Decisions for Dean

Decided on 2026-11-21:

- **Intention is inferred.** Kairos works out what the conversation is for; Dean never
  picks it from a menu (section 3.4).
- **In the moment, the answer wins.** A repeat question is answered. Handing the
  thinking back waits for recurrence and slack (sections 3.4 and 7.4).

Decided on 2026-11-24:

- **A lookup result is answered directly.** No move is drawn when it lands
  (section 3.2).
- **The wait is the place for the behavioral choice.** While a slow lookup runs,
  Kairos may test recall on something he has asked before (sections 3.2 and 7.4).

Decided on 2026-11-29:

- **Every turn goes through the decision layer, lookups included.** There is no fast
  path. A lookup that can be chosen without the model starts at the same moment as the
  readers, so it overlaps the second the turn already spends on them (decision 2,
  after spike S8).

- **Every project on the Mac is observable.** None is excluded (decision 4). The plan
  is to redact anything that looks like a key or token before it leaves the Mac.
- **Kairos works out which project a question is about, and adapts how.** Asking for
  clarity sooner, or knowing without asking: whichever earns more (section 4.5).

Still open:

1. **Topology.** Cloud agent with a Mac broker (recommended), or agent on the Mac mini.
2. **Scope of the decision layer.** Decided on 2026-11-29, above.
3. **Navigation.** Scroll and raise only (recommended), or click-to-navigate for named
   apps.
4. **What may leave the Mac.** Decided on 2026-11-29, above.
5. **Prompts as tape.** Import all of Claude Mem's prompts, selected projects, or none.
6. **Who decides what is worth remembering.** A Mirror annotation per topic
   (recommended), or a rule.
7. **The Mac client.** New Swift app, or start from Clicky's MIT code.
8. **Order against existing work.** The night shift and the Laya and preference-study
   plans compete for the same time; Phase F depends on part of the night shift.
9. **When the repository goes public.**
10. **Constitution wording.** Answer-first as a gate rule anchored to the existing
    rule 5 (recommended), or a new sentence in the constitution, which only Dean
    writes.
11. **The rule 1 exception.** On a high-stakes turn with a broken commitment, `comply`
    stays removed even in a bind (recommended, it is what the constitution says
    today), or time pressure relaxes it.
12. **May Kairos start a conversation.** For example, offering a debrief when an agent
    finishes. Speaking first is still read-only, but it is a different product. Not
    designed here.
13. **Rehearsal.** Parked (section 3.4). It needs calendar and meeting sources and a
    marker for role-played turns.
14. **When the wait-time recall prompt fires.** On any earlier ask of the same thing,
    or only past the recurrence threshold (recommended, so that it stays rare). And
    whether it fires when he is in a bind: it costs no time, but it does ask for
    attention.
15. **Where the first person-to-project mappings live.** A local file outside git
    (recommended), or the database.
16. **When the ask-or-guess threshold learns.** Nightly, with the night shift
    (recommended, it is how everything else here learns, and it pulls N16 and N17
    forward), or inside a session.

---

## Sources

- Pipecat function calling, async calls and intermediate results:
  https://github.com/pipecat-ai/docs/blob/main/pipecat/learn/function-calling.mdx
- Pipecat iOS client and transports:
  https://github.com/pipecat-ai/docs/blob/main/api-reference/client/ios/overview.mdx
- Clicky, original repository: https://github.com/farzaa/clicky
- Clicky, note on newer work being private: https://github.com/R44VC0RP/clicky
- Clicky 2 listing: https://www.producthunt.com/products/clicky-2
- Accessibility tree versus screenshots: https://github.com/bambushu/screenread
- Accessibility API coverage notes:
  https://jorvik-software.pages.dev/notes/2026/04/07/the-accessibility-api-is-underrated
- ScreenCaptureKit: https://developer.apple.com/documentation/screencapturekit.md
