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
        N4[N4 Readers: interpretation sampler, stakes, cheap features]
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
        N12[N12 Memory digests + trait abstraction, per-fact precision]
        N13[N13 Editable learned-about-you UI + Pydantic-to-TS type codegen]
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
- **M3 — It visibly learns** (end of P3): digests exist with per-fact precision; the
  "what I've learned about working with you" view renders and grows.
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
before anything writes to it. Tables: `users`, `theta` (per-user posterior params),
`traces` (turn-level JSONB: raw + calibrated features, gated arm set, draws, chosen arm,
playbook version, response, downstream signals appended later), `digest_facts`
(text, embedding, attestation count, recency, outcome-verified flag), `signals`
(behavioral events keyed to traces). Alembic migrations; all access behind a repository
interface (Postgres is swappable); no string-interpolated SQL.
*Deps: N1. Accept: migrations apply cleanly; repository round-trips every entity.*

### Phase 1 — Decision layer (`api/kairos/decision/`)

**N3 — Sensei corpus.** `api/sensei/constitution.md` (hard constraints: never flatter,
never foster dependency, ground challenge in stated history); per-arm `playbooks/*.md`
(how to perform the move) and `rubrics/*.md` (how the night judge grades it). Loaded at
boot, versioned by content hash into traces. Constitution is human-edited only — no
optimizer ever touches it.
*Deps: N0. Accept: corpus loads; every arm has a playbook + rubric; hash lands in traces.*

**N4 — Readers.** Three parallel async extractors under a hard timeout
(`asyncio.gather`, degrade to priors on miss): (a) interpretation sampler — k paraphrases
of user intent via a cheap OpenRouter model, embedded and clustered; **run twice, with
and without the memory digest** — memory-free scatter = evidence uncertainty, conditioned
scatter = posterior uncertainty, divergence = a first-class feature (the
closeness-communication-bias detector); (b) stakes classifier — one cheap call,
digest-conditioned; (c) local features — bge-small embedding (sentence-transformers,
CPU), turn count, rephrase rate, idiographic z-scores vs. this user's own running
baselines; (d) prosodic features — pause-before-answer, speech rate, filler rate,
response latency — derived from Deepgram word timings, again as z-scores against this
user's own baselines, never population norms (how it was said, not just what). The
prosodic slots are defined in the schema here so traces stay stable, but they only
populate once N9 delivers timing data; until then they carry nulls. Until N12 exists,
the digest input is empty and the dual-run degenerates gracefully to a single run.
*Deps: N1. Accept: feature vector returned under budget on live calls; timeout path tested.*

**N5 — Calibration interface.** Per-signal, per-model staircase abstraction with three
implementations: identity (day one), Platt (small-data), isotonic (data-rich, fit in
N16). The decision layer only ever consumes calibrated features. Stored/versioned so
night refits hot-swap.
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

### Phase 2 — Voice loop

**N8 — Pipecat agent.** `api/` service joining a Daily room: Deepgram streaming STT →
LLM (OpenRouter) → ElevenLabs streaming TTS. Interim transcripts surfaced to app code;
barge-in cancels TTS and emits a friction signal event. Sentence-boundary aggregation
into TTS for early first-audio.
*Deps: N1. Accept: round-trip echo conversation with a stub LLM prompt.*

**N9 — Wire the decision layer in.** Readers fire speculatively on interim transcripts
while the user is still talking; on final transcript, re-fire only if materially
different; decision resolves before LLM dispatch; winning playbook prepends. Deepgram
word timings start feeding N4's prosodic slots here (pause, pace, fillers vs. the user's
own baselines). Latency budget instrumented end-to-end (speech-end → first-audio).
*Deps: N7, N8. Accept: arm visibly changes model behavior; prosodic features populate in
traces; p95 speech-end→first-audio measured and logged.*

**N10 — Frontend.** Next.js app: Daily room join via `daily-js`, push-to-talk (pointer
events + spacebar hold), Framer Motion orb reflecting turn state, `useReducer` turn
machine (idle → listening → deciding → speaking). Desktop-first.
*Deps: N0. Accept: hold-to-talk conversation against N8's agent.*

**N11 — Session plumbing + trace logging.** Room-creation endpoint, user identity
(simple token — no auth build-out for MVP), agent spawn per session, full trace rows
written per turn including downstream in-session signals (rephrase, barge-in, completion).
*Deps: N9, N10. Accept: M2 — a real conversation produces inspectable trace rows.*

### Phase 3 — Memory & visible learning

**N12 — Memory digests + trait abstraction.** Nightly job derives digest facts **from
verbatim traces, from scratch — never by editing prior digests** (no
retelling-entrenchment). Each fact carries attestation count, recency, outcome-verified
flag; retrieval passes precision alongside content; pgvector index. Above the facts, a
periodic reflection pass compresses many attested facts into a small set of generalized
traits (exemplar→prototype), each trait carrying provenance pointers to the facts that
support it and a precision inherited from theirs — so calibration transfers across
adjacent situations instead of every domain re-attesting from scratch. Traits obey the
same rule as facts: re-derived from the layer below, never incrementally edited. Digest
(facts + traits) feeds N4's readers next session.
*Deps: N2, N11. Accept: facts re-derive deterministically from the tape; traits cite
their supporting facts; precision metadata present; reader consumes digest.*

**N13 — "What I've learned about you" UI.** Renders θ movement (arm preferences, error
bars shrinking) and digest facts/traits weighted by precision (attested bold,
single-mention faint). **Editable, not passive** — the negotiated-allocation half of
transactive memory: the user can confirm a fact (becomes high-precision, user-attested),
contest it (precision re-widens; the fact is marked disputed, but the verbatim tape is
never deleted), or annotate it. Corrections are logged as first-class signals with
provenance, so the night shift learns from the renegotiation itself. TS types generated
from Pydantic JSON Schema — no hand-maintained mirrors. Includes the occasional
retrospective card ("was that push right, knowing what happened?") as a gold-label
source — but see N15/N16 for how those labels are contained.
*Deps: N11, N12. Accept: M3 — view grows across two real sessions; a contested fact
visibly loses precision and stops informing readers at full weight; codegen in CI.*

### Phase 4 — Night shift (`api/kairos/nightshift/`)

**N14 — Signals + credit assignment.** Detectors over the tape: rephrase, backtrack,
task completion, barge-in, "I did the thing" delayed confirmations. Walks traces
backward to pin outcomes on the arm choices that caused them (labeling pyramid tiers
1–2).
*Deps: N11. Accept: synthetic traces with known ground truth get correctly attributed.*

**N15 — Offline judge.** Tier 3: sample responses k times, cluster with an NLI model
(semantic entropy), grade against the arm's rubric with a frontier model via OpenRouter.
Judge output gated by agreement (kappa) with human labels from N13's cards before it
feeds anything downstream — **but retrospective cards are themselves audited first**:
a retrospective label only counts as gold where it doesn't contradict tier-1/2 evidence
on the same trace. Self-report is the most miscalibrated tier in the pyramid (a
comfortable wrong answer rates "right" for the same reason idealization beats accuracy
in relationships), so kappa against uncross-checked cards would re-import the exact bias
the daytime architecture exists to avoid.
*Deps: N3, N14. Accept: judge runs on a night's traces; kappa computed and thresholded;
a card contradicting a tier-1 outcome is excluded from the gold set and logged.*

**N16 — Refits + posterior recompute.** scikit-learn isotonic staircases refit per
signal/model from labeled outcomes (falling back to Platt under data thresholds); bandit
posteriors batch-recomputed from judged traces, correcting the day's provisional online
updates; error bars re-widened where evidence proved misleading. Label weighting is
explicit: where a retrospective label conflicts with behavioral signal on the same
trace, the behavioral signal wins the refit and the retrospective label is discounted —
and the conflict is *surfaced to the user* (the claim-vs-endorse gap is product surface,
not noise to average away).
*Deps: N5, N14, N15. Accept: M4 — before/after posterior diff is inspectable; staircase
versions bump; a synthetic conflicting-label case demonstrably resolves toward behavior.*

**N17 — Cron + labeling queue.** Railway cron service ordering N12 → N14 → N15 → N16;
Braintrust for trace viewing + the weekly labeling queue; per-call token and latency
logging throughout.
*Deps: N16. Accept: full night runs unattended on real data; failures alert, not silently
skip.*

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
property tests, latency-budget tests. Runs in CI; required before any playbook or
staircase promotion.
*Deps: N7. Accept: suite green; a deliberately-broken gate fails it.*

**N21 — Railway deploy.** Agent service, night cron, Postgres (pgvector template);
Vercel or Railway for `src/`. Secrets only in service envs.
*Deps: N11, N17. Accept: production conversation end-to-end; night runs on schedule.*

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
KAIROS_READER_TIMEOUT_MS=250
KAIROS_GAMMA_DEFAULT=0.3
```

## Standing design rules (from Research/, enforced throughout)

1. **Asymmetric evolvability.** Playbooks evolve fast, rubrics slow, constitution never
   (human hands only). The optimizer that improves behavior must not be able to relax
   values.
2. **No confidence from familiarity.** Error bars shrink on demonstrated accuracy only —
   never on elapsed time or interaction count.
3. **Dual-run interpretation.** Memory-conditioned confidence is always compared against
   memory-free confidence; the divergence is a feature, not a bug to smooth over.
4. **Digests re-derive from the verbatim tape.** Never summarize a summary.
5. **The model is never the sensor.** Uncertainty is measured by infrastructure around
   the model (scatter, staircases, outcomes), never by asking it to introspect.
6. **Self-report never outranks the tape.** Retrospective labels are audited against
   behavioral outcomes before they count as gold; where they conflict, behavior wins the
   refit and the conflict is shown to the user rather than silently averaged.
7. **The memory view is negotiated, not broadcast.** Users can confirm, contest, and
   annotate what the system has attested about them; contests re-widen precision but the
   verbatim tape is never rewritten.
