# Kairos — MVP Plan (DAG of work steps)

Kairos is a per-user, per-turn judgment layer for voice AI: before the model speaks, a
constrained contextual bandit picks the *move* (comply, clarify, push back, admit
ignorance...), learns each user's prices for those moves over time, and does it inside a
constitution it cannot rewrite.

## Locked decisions

- **Transport:** Daily (Pipecat's native transport; `daily-js` on the web).
- **Models:** OpenRouter for all LLM calls (readers, main response, night judge). Model
  slugs, temperatures, and token limits live in config/env — never hardcoded.
- **Repo shape:** `src/` — Next.js 15 + React 19 + TS (strict) + bun + Tailwind/shadcn.
  `api/` — Python 3.12 + uv; Pipecat agent, decision layer, night shift, Alembic
  migrations. Sensei corpus (constitution/playbooks/rubrics) lives at `api/sensei/` as
  versioned markdown.
- **Build order:** voice loop comes early (no text-harness prerequisite). The replay
  harness arrives with the night shift, where it's needed for credit assignment anyway.
- **State:** Postgres + pgvector (Railway). θ per user, memory digests, JSONB trace log.

## The DAG

```mermaid
graph TD
    subgraph P0 [Phase 0 — Foundations]
        N0[N0 Repo scaffold: src/ + api/ + .env.example]
        N1[N1 Config layer - Pydantic settings, OpenRouter]
        N2[N2 Trace schema + Postgres/pgvector + Alembic + repository]
    end

    subgraph P1 [Phase 1 — Decision layer]
        N3[N3 Sensei corpus: constitution, playbooks, rubrics]
        N4[N4 Readers: tiered interpretation runs, stakes, prosody slots]
        N5[N5 Calibration interface - staircase stubs]
        N6[N6 Constitution gate + Thompson bandit]
        N7[N7 Decision orchestrator: features to arm to playbook]
    end

    subgraph P2 [Phase 2 — Voice loop]
        N8[N8 Pipecat agent: Daily + Deepgram + ElevenLabs + OpenRouter]
        N9[N9 Decision layer wired into agent, speculative readers]
        N10[N10 Frontend: room join, push-to-talk, orb, turn machine]
        N11[N11 Session plumbing + end-to-end trace logging]
    end

    subgraph P3 [Phase 3 — Memory and visible learning]
        N12[N12 Digests + conditioned traits + narrative synthesis]
        N13[N13 The Mirror: editable learned-about-you UI + type codegen]
    end

    subgraph P4 [Phase 4 — Night shift]
        N14[N14 Behavioral signal detectors + credit assignment]
        N15[N15 Offline judge: sampling, NLI clustering, rubric grading]
        N16[N16 Isotonic refits + batch posterior recompute]
        N17[N17 Cron wiring + labeling queue]
    end

    subgraph P5 [Phase 5 — Evolution and hardening]
        N18[N18 GEPA playbook evolution behind diff review]
        N19[N19 Onboarding elicitation: pairwise pairs load theta priors]
        N20[N20 Eval suite: clarify/abstain regression tests]
        N21[N21 Railway deploy: agent, night cron, Postgres]
    end

    N0 --> N1
    N0 --> N3
    N0 --> N10
    N1 --> N2
    N1 --> N4
    N1 --> N8
    N2 --> N5
    N2 --> N6
    N3 --> N6
    N4 --> N7
    N5 --> N7
    N6 --> N7
    N7 --> N9
    N8 --> N9
    N9 --> N11
    N10 --> N11
    N11 --> N12
    N11 --> N14
    N12 --> N13
    N3 --> N15
    N14 --> N15
    N5 --> N16
    N14 --> N16
    N15 --> N16
    N16 --> N17
    N17 --> N18
    N6 --> N19
    N10 --> N19
    N7 --> N20
    N11 --> N21
    N17 --> N21
```

**Critical path to a demo:** N0 → N1 → N2 → N3/N4/N5/N6 → N7 → N9 → N11 (with N8, N10 in
parallel off N1/N0). Everything in P3–P5 makes the demo *true over time*; P0–P2 makes it
exist.

## Milestones

- **M1 — The layer decides** (end of P1): given a transcript turn + a user id, the
  orchestrator returns calibrated features, the gated arm set, a Thompson draw, and a
  compiled playbook prompt. Verifiable in a pytest, no audio needed.
- **M2 — It speaks** (end of P2): push-to-talk conversation in the browser; every turn
  logged as a full trace row (features, draws, arm, response, barge-ins).
- **M3 — It visibly learns** (end of P3): facts, conditioned traits, and a narrative
  exist with per-channel provenance; the Mirror renders, grows, and takes corrections.
- **M4 — The night trues the dice** (end of P4): credit assignment runs on real traces,
  staircases refit, posteriors batch-recomputed, daytime updates corrected.

## Node details

### Phase 0 — Foundations

**N0 — Repo scaffold.** `src/` via `bun create next-app` (TS strict, Tailwind, shadcn
init); `api/` via `uv init` (Python 3.12, ruff configured). Root `.env.example`
enumerating every variable any code reads (see Env vars below). README with run
instructions.
*Deps: none. Accept: both apps boot locally; `ruff check` and `bun run build` pass.*

**N1 — Config layer.** Pydantic Settings in `api/`: OpenRouter base URL + key; model
slugs for readers / main / judge; temperatures; token limits; reader timeout budget
(default 250ms); Thompson exploration clamps; γ default. Fail-fast validation at boot.
*Deps: N0. Accept: missing/invalid env fails loudly at startup with the variable named.*

**N2 — Trace schema + repository.** The most important table in the repo — designed
before anything writes to it. Tables:

- `users`; `theta` (per-user posterior params).
- `traces` — turn-level JSONB: raw + calibrated features (each stored as a
  **(value, reliability) pair**, not a bare scalar), gated arm set, draws, chosen arm,
  playbook version, response, downstream signals appended later.
- `digest_facts` — text, embedding, **context embedding** (for diversity clustering),
  recency, **verifiable-by-tape flag**, and **precision decomposed by provenance
  channel**: behaviorally-attested / stated-in-conversation / user-confirmed. Channels
  never collapse into one scalar.
- `traits` — dimension, base tendency, **exception list** (context, direction,
  supporting fact ids), **evidence scope** (contexts covered), per-channel precision.
- `narratives` — versioned free-text synthesis with citations to traits/facts.
- `signals` — behavioral events keyed to traces; each detector type carries a
  **reliability score** that the night shift audits (see N16).

Alembic migrations; all access behind a repository interface (Postgres is swappable);
no string-interpolated SQL.
*Deps: N1. Accept: migrations apply cleanly; repository round-trips every entity;
provenance channels round-trip without merging.*

#### Reasons for decisions — Phase 0

- **Trace schema before any feature code**: every learning loop downstream (credit
  assignment, refits, digests) reads nothing but the tape; a schema retrofit after
  traffic exists is a migration, before traffic it's a column decision.
- **Precision decomposed by provenance channel, in the schema**: idealization bias and
  RLHF sycophancy are the same failure — first-person signals inflating confidence
  (Murray et al. 1996; Sharma et al. 2023). Keeping channels separate at the storage
  layer means no downstream consumer *can* silently merge self-report into
  behavioral evidence.
- **(value, reliability) pairs for features**: signals lie in different ways and
  degrade under different conditions (network jitter vs. genuine hesitation); carrying
  reliability alongside value lets the calibration layer discount per-signal instead of
  trusting uniformly.
- **Verifiable-by-tape flag on facts**: behavior can only cap claims it can actually
  speak to; preference/identity claims ("I'm vegetarian") have no behavioral referee and
  self-report is legitimately primary there.
- **Repository interface, Alembic, no interpolated SQL**: the store will change
  (Railway → wherever); the interface is what keeps that a swap instead of a rewrite.
- **Pydantic Settings with fail-fast boot**: nothing operationally tunable is
  hardcoded; a missing model slug should fail at startup with a name, not at 2am with a
  stack trace.

### Phase 1 — Decision layer (`api/kairos/decision/`)

How the bandit sits between the readers and the model:

```mermaid
flowchart TD
    X["Turn features x_t<br/>(calibrated, with reliability weights)"] --> GATE{"Constitution gate<br/>hard rules, evaluated first"}
    GATE -->|"feasible arm set A_safe"| DRAW["Thompson sampling:<br/>one draw per arm from posterior at phi(x_t, a)<br/>exploration clamped on high-stakes turns"]
    THETA[("theta per user — Postgres<br/>posterior mean + error bars<br/>lives outside any context window")] --> DRAW
    DRAW --> WIN["Highest draw wins"]
    WIN --> PB["Winning arm's playbook.md<br/>prepends to system prompt"]
    PB --> LLM["Main model performs the move<br/>(never knows a bandit exists)"]
    LLM --> TRACE[("Trace row: features, draws,<br/>arm, response, signals")]
    TRACE -.->|"night shift: credit assignment<br/>corrects theta in batch"| THETA
```

**N3 — Sensei corpus.** `api/sensei/constitution.md` (hard constraints: never flatter,
never foster dependency, ground challenge in stated history); per-arm `playbooks/*.md`
(how to perform the move) and `rubrics/*.md` (how the night judge grades it). Loaded at
boot, versioned by content hash into traces. Constitution is human-edited only — no
optimizer ever touches it.
*Deps: N0. Accept: corpus loads; every arm has a playbook + rubric; hash lands in traces.*

**N4 — Readers.** Parallel async extractors under a hard timeout (`asyncio.gather`,
degrade to priors on miss):

- **(a) Tiered interpretation sampler** — k paraphrases of user intent via a cheap
  OpenRouter model, embedded and clustered; **one run per memory tier present**:
  memory-free always; fact-conditioned when facts are retrieved; trait-conditioned when
  traits are retrieved. This yields a **divergence chain** — u_evidence vs. u_facts vs.
  u_traits — attributing confidence to the layer that introduced it. The trait arm is
  skipped when no trait informs the turn (no measurement, no cost). Before N12 exists
  this degenerates gracefully to the memory-free run alone.
- **(b) Stakes classifier** — one cheap call, digest-conditioned.
- **(c) Local features** — bge-small embedding (sentence-transformers, CPU), turn
  count, rephrase rate, idiographic z-scores vs. this user's own running baselines.
- **(d) Timing-based prosody (scoped subset)** — pause-before-answer, speech rate,
  filler rate, response latency from Deepgram word timings, as z-scores against this
  user's own baselines, never population norms. Response latency is **centered on the
  session median** before z-scoring (removes connectivity common-mode), and every
  prosodic feature carries a **reliability weight** discounted by within-session jitter
  variance. Pitch/energy/voice-quality are explicitly *not* in this slice — they need
  raw-audio analysis (Pipecat exposes frames; post-MVP). Slots defined here for schema
  stability; populated from N9; null until then.

*Deps: N1. Accept: feature vector returned under budget on live calls; timeout path
tested; trait-conditioned run provably skipped when no trait retrieved.*

**N5 — Calibration interface.** Per-signal, per-model staircase abstraction with three
implementations: identity (day one), Platt (small-data), isotonic (data-rich, fit in
N16). Consumes (value, reliability) pairs; the decision layer only ever sees calibrated
features. Stored/versioned so night refits hot-swap.
*Deps: N2. Accept: swapping curves changes downstream scores without touching callers.*

**N6 — Constitution gate + bandit.** Gate: given context, returns the feasible arm set —
hard, rule-based, evaluated before any scoring. Bandit: hand-rolled numpy Bayesian linear
model per arm over the feature map; Thompson draw within the feasible set; exploration
clamps (probability floors; no exploration on high-stakes turns); θ read/written through
the repository. New users start at population priors.
*Deps: N2, N3. Accept: deterministic under seeded RNG in tests; gated arms provably never
drawn; θ persists across sessions.*

**N7 — Decision orchestrator.** The 300ms path as one function: features (N4) →
calibrate (N5) → gate + draw (N6) → compile winning playbook + digest into the system
prompt. Returns a `Decision` object that is also the first half of a trace row. Logs
latency per stage.
*Deps: N4, N5, N6. Accept: M1 pytest — transcript in, decision + prompt out, trace row
written.*

#### Reasons for decisions — Phase 1

- **Uncertainty measured by infrastructure, never introspection**: models verbalize
  doubt then act certain anyway, and abstention skill is statistically independent of
  task skill — so u_t comes from interpretation scatter and staircases around the model,
  not from asking it how confident it feels.
- **Tiered interpretation runs (the divergence chain)**: the closeness-communication
  bias (Savitsky et al. 2011) — familiarity masquerading as understanding — would
  otherwise be built directly into the readers: richer memory tightens interpretation
  scatter because the *prior* is doing the interpreting. Running per-tier isolates
  whose confidence it is. The trait arm exists because a compressed, confident trait is
  a stronger construal prior than caveated facts (Kunda & Sherman-Williams 1993) — the
  most likely side door for the bias to re-enter.
- **Trait arm as calibration instrument, not just guard**: when trait-conditioned reads
  diverge from fact-conditioned reads and the night shift finds the turn went badly,
  that's direct evidence the trait is over-precise — the same instrument that detects
  the bias live generates the outcome data that recalibrates the layer causing it.
- **Constitution as a gate before scoring, not a term in the reward**: values encoded
  as constraints can't be traded away for points (the Constitutional-AI insight);
  anything in the objective is negotiable to an optimizer, anything in the feasible set
  is not.
- **Thompson sampling over per-arm posteriors**: exploration proportional to the
  system's own ignorance — wide error bars explore, proven arms exploit — with no
  ε-greedy hack randomly refusing users; clamps keep exploration off high-stakes turns
  where errors are expensive.
- **Hand-rolled numpy bandit**: the math is ~20 lines and every design question
  downstream (what corrects θ, what re-widens bars) requires owning it; an RL library
  would obscure the one component that must stay inspectable.
- **Timing-only prosody, named as a subset**: idiographic cue reading (Ensenberg-Diamant
  et al. 2025) says cue→state mappings are person-specific — hence z-scores against the
  user's own baseline, never population sentiment. Scoping it honestly (timing now,
  pitch/energy later) prevents "prosody" from reading as done when it's one slice.

### Phase 2 — Voice loop

One turn, end to end:

```mermaid
sequenceDiagram
    participant U as User
    participant W as Web app (src/)
    participant A as Agent (Pipecat, via Daily)
    participant DG as Deepgram STT
    participant R as Readers
    participant DL as Decision layer
    participant LLM as OpenRouter LLM
    participant TTS as ElevenLabs

    U->>W: presses talk toggle, speaks
    W->>A: mic audio (Daily room)
    A->>DG: streaming audio
    DG-->>A: interim transcripts + word timings
    A->>R: speculative fire on complete-looking interim
    R-->>DL: features (u chain, stakes, prosody, cues)
    U->>W: presses again to close mic
    DG-->>A: final transcript (endpointing window)
    A->>R: re-fire only if final differs materially
    DL->>DL: calibrate, gate, Thompson draw (~1ms, in-process)
    DL->>LLM: prompt = playbook + digest + conversation
    LLM-->>A: token stream
    A->>TTS: first sentence boundary pushed immediately
    TTS-->>U: first audio (target 0.8-1.2s after speech end)
    Note over U,A: barge-in: user speaks over TTS -> cancel stream,<br/>flush buffer, log friction signal to trace
    A->>A: write full trace row
```

The latency trick: the readers run *during* the user's speech (on interims) and inside
Deepgram's endpointing silence window — deliberation mostly costs nothing.

**N8 — Pipecat agent.** `api/` service joining a Daily room: Deepgram streaming STT →
LLM (OpenRouter) → ElevenLabs streaming TTS. Interim transcripts surfaced to app code;
barge-in cancels TTS and emits a friction signal event. Sentence-boundary aggregation
into TTS for early first-audio. Deepgram configured to **preserve disfluencies**
(`filler_words` on) — verified by test, since a cleaned transcript would leave the
filler-rate feature silently reporting zero forever.
*Deps: N1. Accept: round-trip echo conversation with a stub LLM prompt; a deliberately
disfluent test utterance produces a nonzero filler count.*

**N9 — Wire the decision layer in.** Readers fire speculatively on interim transcripts
while the user is still talking; on final transcript, re-fire only if materially
different; decision resolves before LLM dispatch; winning playbook prepends. Deepgram
word timings start feeding N4's prosodic slots here (session-median-centered, with
jitter-based reliability discounts). Latency budget instrumented end-to-end (speech-end →
first-audio).
*Deps: N7, N8. Accept: arm visibly changes model behavior; prosodic features populate in
traces with reliability weights; p95 speech-end→first-audio measured and logged.*

**N10 — Frontend.** Next.js app: Daily room join via `daily-js`, toggle-to-talk (pointer
or spacebar: press to open the mic, press again to close), Framer Motion orb reflecting
turn state, `useReducer` turn machine (idle → listening → deciding → speaking).
Desktop-first.
*Deps: N0. Accept: toggle-to-talk conversation against N8's agent.*

**N11 — Session plumbing + trace logging.** Room-creation endpoint, user identity
(simple token — no auth build-out for MVP), agent spawn per session, full trace rows
written per turn including downstream in-session signals (rephrase, barge-in, completion).
*Deps: N9, N10. Accept: M2 — a real conversation produces inspectable trace rows.*

#### Reasons for decisions — Phase 2

- **Speculative readers on interim transcripts**: the ~300ms deliberation budget hides
  inside the STT endpointing window the user can't perceive — chronos spent where kairos
  is free.
- **Barge-in as a logged signal, not just a UX fix**: an interruption is a real-time
  measurement of friction cost f_a for the arm being performed; throwing it away wastes
  the cheapest honest label the system gets.
- **Filler-word config verified by test**: a feature whose upstream silently strips its
  signal looks identical to a working feature reading zero — the failure mode is
  invisible by construction, so only an end-to-end test catches it.
- **Session-median centering for latency**: connectivity shifts every turn in a session
  together; hesitation is a *within*-session deviation. Centering removes the
  common-mode confound so a bad network day doesn't read as a nervous user.
- **Sentence-boundary TTS streaming**: perceived responsiveness is governed by
  first-audio, not last-token; the tail pipelines invisibly behind playback.
- **Push-to-talk over VAD for MVP**: explicit turn boundaries make endpointing
  deterministic and sidestep mobile-Safari VAD pain while the decision layer is the
  thing being proven.

### Phase 3 — Memory & visible learning

How memory is represented — four layers, each re-derived from the one below, never
edited in place:

```mermaid
flowchart TD
    TAPE[("Layer 0 — Verbatim tape<br/>immutable trace rows")]
    FACTS["Layer 1 — Digest facts<br/>precision per channel: behavioral / stated / user-confirmed<br/>+ verifiable-by-tape flag + context embedding"]
    TRAITS["Layer 2 — Conditioned traits<br/>base tendency + if-then exceptions + evidence scope<br/>precision weighted by context diversity"]
    NARR["Layer 3 — Narrative synthesis<br/>free text, cites traits and facts"]
    READERS["Readers (N4) — perception"]
    PROMPT["Main model system prompt — expression"]
    USER["User via the Mirror (N13)"]

    TAPE -->|"re-derived from scratch nightly"| FACTS
    FACTS -->|"reflection: congruent evidence -> base tendency;<br/>clustered contradictions -> exceptions;<br/>diffuse contradictions -> precision haircut"| TRAITS
    TRAITS -->|"re-derived, never incrementally edited"| NARR
    FACTS -->|"fact-conditioned run"| READERS
    TRAITS -->|"trait-conditioned run + divergence guard"| READERS
    NARR -->|"expression only"| PROMPT
    NARR -.->|"never feeds perception"| READERS
    USER -->|"confirm / contest / annotate<br/>user-confirmed channel; behavior-capped on checkable claims"| FACTS
    USER -->|"annotations parsed into<br/>exception hypotheses"| TRAITS
```

**N12 — Digests, conditioned traits, narrative synthesis.** Nightly job, three outputs:

- **Facts** derived **from verbatim traces, from scratch — never by editing prior
  digests** (no retelling-entrenchment). Each fact carries per-channel precision,
  recency, verifiable-by-tape flag, context embedding; pgvector index; retrieval passes
  precision alongside content.
- **Conditioned traits** via a reflection pass with an explicit contradiction step:
  congruent facts form a candidate base tendency; *contradicting* facts are clustered by
  context — if they cluster, they become a visible **if-then exception** ("prefers
  directness, except money topics"); if they're diffuse, the trait takes a **precision
  haircut** instead. Incongruence always does something visible: it conditions the trait
  or weakens it, never averages away. Trait precision weights **context diversity**
  (distinct context clusters, not raw fact count), and each trait carries an **evidence
  scope** — applying it outside the contexts its evidence covers incurs an explicit
  out-of-scope discount. The recompute is a **full-history precision-weighted
  posterior**, not a recency-weighted rolling estimate; genuine change is handled by
  **change-point detection** (rising per-turn surprise + recent evidence diverging from
  the full-history posterior → pre-shift evidence demoted to a widened prior, not
  deleted). Trait-precision haircuts also arrive from N16 when trait-conditioned reads
  proved wrong.
- **Narrative synthesis** — a short, cited, free-text relational profile ("trust on X,
  double-check on Y"), re-derived from scratch, versioned. **Consumption rule: narrative
  conditions expression (main model prompt, Mirror UI), never perception (readers).**

*Deps: N2, N11. Accept: facts re-derive deterministically from the tape; a synthetic
contradiction cluster produces an exception while diffuse contradictions produce a
haircut; a narrow-context trait shows lower precision than a diverse-context trait with
equal fact count; narrative provably absent from reader inputs.*

**N13 — The Mirror ("what I've learned about you").** Renders θ movement, facts, traits
with exceptions, and the narrative — all weighted by precision and badged by provenance.
**Editable, not passive** — the negotiated-allocation half of transactive memory:

- **Confirm** — logs into the *user-confirmed channel*. On verifiable-by-tape claims,
  confirmation never lifts effective precision above what behavioral evidence supports;
  a confirm that conflicts with the tape surfaces as a claim-vs-tape tension instead of
  averaging. On non-checkable claims (preferences, identity), the user's word is
  primary.
- **Contest** — precision re-widens, fact marked disputed; the verbatim tape is never
  deleted.
- **Annotate** — parsed at ingest into a structured if-then `(context, adjustment)` and
  injected into the trait layer's **exception list as a user-attested hypothesis** the
  tape then tests — confirmed by subsequent behavior it gains behavioral attestation;
  contradicted, it surfaces.

Rendered trait labels use **display hysteresis** (no flip until the posterior crosses
with margin) — presentation damping only; underlying numbers stay visible and honest.
Includes the occasional retrospective card ("was that push right, knowing what
happened?") as a gold-label source — contained per N15/N16. TS types generated from
Pydantic JSON Schema — no hand-maintained mirrors.
*Deps: N11, N12. Accept: M3 — view grows across two real sessions; a contested fact
visibly loses precision and stops informing readers at full weight; a confirm on a
checkable claim with conflicting tape evidence produces a surfaced tension, not a
precision bump; codegen in CI.*

#### The Mirror — UI spec

One page, dark, calm, shadcn primitives, Framer Motion on state changes. Every element
obeys two laws: nothing renders without a provenance badge and a confidence weight, and
every claim is clickable through to the tape excerpts that support it.

- **License meter** (header). A thin arc labeled "earned candor" — relationship
  maturity: how much license the user has granted Kairos through demonstrated accuracy.
  It fills with *outcomes*, not time. Tooltip: "Push-back unlocked at 40%. You're at 62%."
- **The dice board.** One horizontal interval bar per move (comply, clarify, push back,
  admit ignorance): posterior mean as a dot, error bar as the band, each week's position
  ghosted behind so narrowing is *visible*. Plain-language captions, e.g. "Push-back:
  earns its friction 64% of the time in high-stakes moments — still a wide bar, still
  learning."
- **When asking beat answering.** The counterfactual stats panel, sparklines over
  weeks: *"When Kairos asked instead of answering: you rephrased 71% less"*, *"Socratic
  moves led to a kept commitment 2.3x more often than direct answers"*, *"Times you were
  annoyed by a clarifying question that turned out necessary: 8 of 11."*
- **Blind-spot cards.** The traits a human doesn't self-report, computed from behavioral
  signal and badged accordingly: **Shortcut-seeking** ("on high-stakes questions, you
  push for the quick answer 43% of the time — up from 31%"); **Validation fishing**
  ("when you re-ask the same question, 78% of the time it's after an answer you didn't
  like, not an unclear one"); **Follow-through gap** ("commitments stated vs. confirmed
  done: 81% early week, 34% Friday"); **Retreat pattern** ("after a push-back, you
  changed the subject 5 of last 9 times"). Each card: provenance badge
  (behaviorally-attested bold; stated faint), confidence weight, and a "show me the
  tape" affordance.
- **You say / the tape says.** Two-column conflict panel — the claim-vs-endorse gap
  surfaced, never averaged: *"You say: I want to be challenged more. The tape says:
  challenge moves get interrupted 3x more than comfort moves."* With a "this is worth
  sitting with" framing, not an accusation.
- **The constellation.** Force-directed graph of the memory itself: traits as hubs,
  facts as satellites, exceptions as clearly-marked orbit breaks ("directness — except:
  money"). Node size = precision, color = provenance channel, contested nodes visibly
  dimmed. Click any node: confirm / contest / annotate inline — the editing surface *is*
  the visualization.
- **Drift river.** Traits over time as flowing bands, with change-point markers:
  "Kairos re-based this trait 3 weeks ago — evidence before then holds less weight."
  Labels flip only with hysteresis margin.
- **Retro inbox.** The occasional one-tap retrospective cards, framed after outcomes:
  "Last Tuesday's push about the gym — right call? 👍 👎".

**Reasons for the UI shape:** visible learning is the day-2 retention answer (an
apprentice visibly taking notes is forgiven; a black box claiming to learn is not); the
constellation renders precision honestly so confidence is *earned on screen* rather than
implied; blind-spot cards are behaviorally attested precisely because self-report can't
see them; the conflict panel operationalizes "surface, don't average"; and the whole
page doubles as the gold-label source (retro inbox) without ever becoming homework.

#### Reasons for decisions — Phase 3

- **Facts re-derived from the verbatim tape, never edited**: retelling entrenches
  whatever version was last recalled regardless of fidelity (Hirst & Phelps 2016);
  keeping the tape and re-deriving is the one place this architecture is strictly better
  than the human one.
- **Conditioned traits with visible exceptions, not scalars**: schema-incongruent
  evidence gets disproportionate processing in humans precisely because it must be
  explained rather than filed (Hastie & Kumar 1979; McAndrews & Audrain 2022); averaging
  contradictions into a number smooths away exactly the carve-outs that matter. If-then
  contingencies are also the more valuable target anyway (Baldwin's relational schemas).
- **Context-diversity-weighted precision + evidence scope**: cross-situational
  availability is a distinct accuracy stage from raw observation count (Funder 1995) —
  ten consistent facts from one repeated situation are closer to one datum counted ten
  times.
- **Full-history posterior with change-point demotion**: recency-weighted rolling
  estimates thrash near decision boundaries; pure full-history ossifies into Bowlby's
  stale working model. Chronic accessibility's *stabilizing* function (Bargh et al.
  1988) is kept — via evidence weight, not staleness — while genuine change re-bases the
  posterior instead of fighting five years of old votes.
- **Narrative conditions expression, never perception**: compressed, confident
  summaries are the strongest construal priors (Kunda & Sherman-Williams 1993); the
  compression gradient rule keeps the most persuasive layer furthest from the
  measurement path while still letting the sensei speak from a relational gestalt
  (Conway's conceptual self; Generative Agents' cited reflections).
- **Provenance-tagged confirm with a behavioral cap on checkable claims**: confirmation
  on the user's say-so alone is the idealization bias entering through the memory layer —
  the same hole N15 closes in the labeling layer, so the same rule governs both.
- **Annotations as tape-tested exception hypotheses**: a user annotation is mechanically
  a self-supplied if-then; routing it into the trait layer's exception list turns two
  features into one mechanism — and treating it as hypothesis rather than ground truth
  keeps the first-person channel honest.
- **Display hysteresis**: presentation damping without inference smoothing — the UI
  shouldn't flicker at posterior boundaries, and the honest numbers stay one click away.

### Phase 4 — Night shift (`api/kairos/nightshift/`)

The offline pipeline — labels flow up the pyramid, corrections flow down:

```mermaid
flowchart TD
    TAPE[("Day's verbatim traces")] --> T1["Tier 1 — verifiable outcomes<br/>(code ran, commitment confirmed)"]
    TAPE --> T2["Tier 2 — behavioral detectors<br/>(rephrase, backtrack, barge-in, completion)<br/>each with a reliability score"]
    CARDS["Retrospective cards from the Mirror"] --> AUDIT{"Directional audit<br/>vs tiers 1-2 on same trace"}
    AUDIT -->|"consistent"| GOLD["Gold label set"]
    AUDIT -->|"more positive than tape:<br/>discount, surface to user"| EXCL["Exclusion log<br/>(feeds N20 fixtures)"]
    AUDIT -->|"more negative than tape:<br/>hold out of refit"| PROBE["Proxy reliability audit<br/>+ human adjudication queue"]
    T1 --> CA["Credit assignment:<br/>walk outcomes back to arm choices"]
    T2 --> CA
    CA --> JUDGE["Tier 3 — offline judge:<br/>k-sample + NLI clustering + rubric grading"]
    GOLD --> KAPPA{"Kappa gate:<br/>judge agrees with gold?"}
    JUDGE --> KAPPA
    KAPPA -->|"pass"| LABELS["Trusted labels"]
    KAPPA -->|"fail"| FIX["Judge fixed before<br/>labels touch anything"]
    LABELS --> ISO["Isotonic staircase refits<br/>per signal, per model"]
    LABELS --> POST["Batch posterior recompute<br/>theta corrected, bars re-widened"]
    TAPE --> RD["Digest -> traits -> narrative<br/>re-derivation, change-point check"]
    ISO --> AM["Morning redeploy"]
    POST --> AM
    RD --> AM
```

**N14 — Signals + credit assignment.** Detectors over the tape: rephrase, backtrack,
task completion, barge-in, "I did the thing" delayed confirmations. Walks traces
backward to pin outcomes on the arm choices that caused them (labeling pyramid tiers
1–2). Every detector type carries a reliability score, audited in N16.
*Deps: N11. Accept: synthetic traces with known ground truth get correctly attributed.*

**N15 — Offline judge.** Tier 3: sample responses k times, cluster with an NLI model
(semantic entropy), grade against the arm's rubric with a frontier model via OpenRouter.
Judge output gated by agreement (kappa) with human labels before it feeds anything
downstream — **but retrospective cards are themselves audited first, directionally**:
a card **more positive** than tier-1/2 evidence on the same trace is excluded from the
gold set and logged (comfort-biased self-report — the idealization pattern); a card
**more negative** than the behavioral evidence is *not* overridden — it's held out of
the automated refit, queued for human adjudication, and logged against the behavioral
proxy's reliability score, because a completion detector can score a worked-around
failure as success and the user's complaint is the better signal in exactly that case.
*Deps: N3, N14. Accept: judge runs on a night's traces; kappa computed and thresholded;
an over-positive card is excluded and logged; an over-negative card lands in the
adjudication queue and dings the proxy's reliability, not the user's credibility.*

**N16 — Refits + posterior recompute.** scikit-learn isotonic staircases refit per
signal/model from labeled outcomes (falling back to Platt under data thresholds); bandit
posteriors batch-recomputed from judged traces, correcting the day's provisional online
updates; error bars re-widened where evidence proved misleading. Three-way label
resolution (agree / over-positive / over-negative) implemented exactly as N15 specifies —
behavior wins only in the direction the bias actually runs, and every conflict is
surfaced to the user rather than averaged. Trait-precision haircuts issued where
trait-conditioned reads diverged and the turn went badly (closing N4's divergence-chain
loop). Tier-2 proxy reliability scores updated from adjudication outcomes.
*Deps: N5, N14, N15. Accept: M4 — before/after posterior diff is inspectable; staircase
versions bump; a synthetic over-positive conflict resolves toward behavior while a
synthetic over-negative conflict routes to adjudication.*

**N17 — Cron + labeling queue.** Railway cron service ordering N12 → N14 → N15 → N16;
Braintrust for trace viewing + the weekly labeling queue; per-call token and latency
logging throughout.
*Deps: N16. Accept: full night runs unattended on real data; failures alert, not silently
skip.*

#### Reasons for decisions — Phase 4

- **A labeling pyramid instead of one label source**: models grading models is circular
  unless every tier is periodically audited by the tier above it, with a human at the
  top; the pyramid is the standard containment for that circularity.
- **Directional retrospective audit, not a blanket "behavior wins"**: the diagnosed bias
  is *over-positive* self-report (idealization outperforms accuracy in relationship
  satisfaction — Murray et al. 1996). A symmetric rule would also discount honest
  complaints whenever a shallow proxy fires falsely positive — rebuilding the
  look-successful incentive through a different door. Discount the direction the bias
  runs; investigate the proxy in the other direction.
- **Proxy reliability scores — the pyramid audits downward too**: tier-2 detectors are
  noisy by admission; over-negative self-report conflicts are precisely their audit
  data. "Every layer audited by the layer above" was only wired upward; this wires both
  directions.
- **Kappa gating before judge labels count**: agreement is necessary but not sufficient —
  it's measured only against *already-audited* gold, so the judge can't inherit trust
  from contaminated labels.
- **Isotonic per signal per model, Platt under data thresholds**: models lie differently
  in different confidence ranges — a staircase captures range-dependent overconfidence a
  parametric curve smooths away (the UCCI-style result: ECE 0.12→0.03); isotonic
  overfits under a few hundred pairs, so graduation is data-gated.
- **Batch recompute as the authoritative update**: daytime online updates use cheap,
  slightly-wrong signals; overnight credit assignment with outcomes visible moves credit
  properly and re-widens bars where the day's evidence misled — fast loop bends the
  dice, slow loop trues them.
- **Exclusion log as an artifact, not just an audit trail**: which arm types attract
  comfort-biased self-report is a discovered failure catalog — it feeds N20 as
  regression fixtures.

### Phase 5 — Evolution & hardening

**N18 — GEPA playbook evolution.** DSPy/GEPA mutates playbooks against agreement with
human labels; every change lands as a reviewable diff, applied only on approval. Rubrics
evolve slower; constitution never.
*Deps: N17. Accept: a proposed diff traces to the labels that motivated it.*

**N19 — Onboarding elicitation.** 10–20 uncertainty-selected pairwise comparisons
("which response would you rather get?") that load θ priors and playbook anchors — never
the constitution. Collapses the widest error bars before session one.
*Deps: N6, N10. Accept: post-onboarding θ measurably differs from population prior.*

**N20 — Eval suite.** pytest evals including clarify/abstain regression tests (the
known failure mode: capability tuning silently eroding deference), gate-never-violated
property tests, latency-budget tests, and **regression fixtures generated from N15's
exclusion/conflict logs** (the arm types and trace patterns empirically most prone to
comfort-biased labels). Runs in CI; required before any playbook or staircase promotion.
*Deps: N7. Accept: suite green; a deliberately-broken gate fails it; fixture generation
runs against a real exclusion log.*

**N21 — Railway deploy.** Agent service, night cron, Postgres (pgvector template);
Vercel or Railway for `src/`. Secrets only in service envs.
*Deps: N11, N17. Accept: production conversation end-to-end; night runs on schedule.*

#### Reasons for decisions — Phase 5

- **Asymmetric evolvability (playbooks fast, rubrics slow, constitution never)**: if the
  optimization pressure that improves behavior can also touch the values, the system
  learns to relax its own values because relaxed values score better — sycophancy
  rebuilt one level up.
- **Onboarding loads dice, never values**: users legitimately set prices (friction
  tolerance, γ); letting them configure the constitution would ship a settings menu for
  the mirror this product exists not to be.
- **Clarify/abstain regression tests from day one**: reasoning/capability fine-tuning
  measurably degrades abstention (−24%) while confidence rises — nobody's regression
  suites test "does it still know when to ask," so ours must.
- **Conflict-log-derived fixtures**: discovered failure modes become permanent tests —
  the eval suite grows from the system's own audited mistakes rather than hand-imagined
  cases.
- **Diff-gated evolution**: every text mutation traces to the labels that motivated it
  and is revertible via git — inspectability is the difference between an evolving system
  and a drifting one.

## Env vars (`.env.example`, maintained as code grows)

```
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
KAIROS_MODEL_READER=          # cheap/fast slug for readers
KAIROS_MODEL_MAIN=            # main response slug
KAIROS_MODEL_JUDGE=           # frontier slug for the night judge
DAILY_API_KEY=
DEEPGRAM_API_KEY=
ELEVENLABS_API_KEY=
ELEVENLABS_VOICE_ID=
DATABASE_URL=                 # Postgres + pgvector
BRAINTRUST_API_KEY=
KAIROS_READER_TIMEOUT_MS=2000
KAIROS_GAMMA_DEFAULT=0.3
```

## Standing design rules (from Research/, enforced throughout)

1. **Asymmetric evolvability.** Playbooks evolve fast, rubrics slow, constitution never
   (human hands only). The optimizer that improves behavior must not be able to relax
   values.
2. **No confidence from familiarity.** Error bars shrink on demonstrated accuracy only —
   never on elapsed time or interaction count.
3. **Tiered interpretation.** Memory-conditioned confidence is always attributable to
   the memory layer that introduced it (memory-free vs. fact-conditioned vs.
   trait-conditioned); the divergence chain is a feature, not a bug to smooth over.
4. **Everything re-derives from the verbatim tape.** Facts from traces, traits from
   facts, narrative from traits — never summarize a summary, never edit in place.
5. **The model is never the sensor.** Uncertainty is measured by infrastructure around
   the model (scatter, staircases, outcomes), never by asking it to introspect.
6. **Confidence has provenance.** Every precision value decomposes by source channel
   (behavioral / stated / user-confirmed); channels never silently merge; behavioral
   evidence caps effective precision on tape-checkable claims; first-person signals can
   add hypotheses but cannot raise confidence unchecked.
7. **Corrections are asymmetric in the direction the bias runs.** Self-report more
   positive than the tape gets discounted; self-report more negative than the tape
   audits the proxy and routes to adjudication. Conflicts are surfaced to the user,
   never averaged away.
8. **The memory view is negotiated, not broadcast.** Users can confirm, contest, and
   annotate what the system has attested about them; contests re-widen precision but the
   verbatim tape is never rewritten.
9. **Compression gradient.** The more compressed a memory layer, the further it stays
   from the measurement path: facts and traits may inform perception (with the
   divergence guard); narrative informs expression only.
