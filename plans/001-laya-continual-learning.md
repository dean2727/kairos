---
plan_id: "001"
title: "Laya as a move-selection candidate, and how it would keep learning"
status: "proposed"
as_of: "2026-09-29"
branch: "laya-move-candidate"
depends_on: "plans/002-preference-study.md (labels)"
touches_live_path: "no — offline candidate only until Stage 2 is approved"
---

# Plan 001: Laya as a move-selection candidate

**Thesis.** Laya is a *candidate* for one job — scoring which of the six moves fits
a turn — not the new policy. It earns a role only by beating cheaper options in an
offline screening study. If it does, it enters Kairos as one more calibrated signal
*inside* the bandit, which keeps doing personalization and exploration. It never
replaces the gate, the bandit, or θ.

## What Laya is, in plain terms

- **Laya** is an open-weight (Apache-2.0) decision model: a ModernBERT-large
  *encoder* (turns text into vectors, ~395M parameters) plus a small *decision
  head* (2 transformer layers + a scorer, ~26M parameters) that scores a fixed list
  of options in one forward pass. It returns a probability per option; it does not
  generate text.
- **Head-only fine-tuning** means freezing the encoder and training only the head.
  It is cheap (runs on a laptop GPU / Apple MPS), and the head is a small file that
  can be versioned, diffed, and rolled back.
- **What the evidence says.** Out of the box Laya is near chance on new decision
  tasks (typed-decisions: 36% base vs 77% after fine-tuning). A public head-only
  fine-tune for a single judgment went from AUROC 0.57–0.64 to 0.85 on 315 held-out
  real turns — so the frozen encoder carries usable signal *when the head is trained
  on enough labels* (that run used 2,627). AUROC is how well a score separates two
  classes; 0.5 is chance, 1.0 perfect.
- **The honest reason to want it** is latency and ownership: ~35–40 ms per decision
  on a T4 GPU, weights we can train. On CPU it is 10–15× slower (200–500 ms), which
  matters because Railway runs CPU. That has to be measured, not assumed.

## What this branch adds

| Path | What it is |
| --- | --- |
| `api/kairos/laya/settings.py` | `LAYA_*` settings (checkpoint, pinned revision, device, token budgets, head path, training knobs) |
| `api/kairos/laya/prompts/move_question.json` | The versioned Laya question: instructions + one short criterion per arm, derived from `api/sensei/playbooks/` |
| `api/kairos/laya/question.py` | Loads that file, checks it covers every arm in `ARMS`, restricts it to the gate's feasible set, hashes it |
| `api/kairos/laya/state.py` | The evidence packet (summary, prior turns, current turn, optional reader features) and a token-budgeted packer that never drops the current turn |
| `api/kairos/laya/head.py` | Save/load a *head-only* checkpoint (`head.safetensors` + `head_meta.json`) on top of a pinned base |
| `api/kairos/laya/policy.py` | `LayaMovePolicy` — async, off-event-loop scoring over feasible arms; logs tokens + latency per call |
| `api/kairos/laya/dataset.py` | Label schemas shared with the preference study (`MoveExample`, `PairwiseJudgment`) + grouped chronological splits |
| `api/kairos/laya/training.py` | The two losses (acceptable-set log loss, Bradley–Terry pairwise loss) and eval metrics |
| `api/scripts/train_laya_head.py` | Head-only training run: frozen encoder, early stopping, writes a versioned head |
| `api/evals/eval_move_selection.py` | Braintrust screening eval: Laya base, Laya + head, and an always-comply baseline, scored on the same labeled set |

Nothing here is imported by `decide()`, the agent, or the digest. `laya` and `torch`
live in an optional `laya` dependency group, so the deployed images don't grow.

## Where it would sit (Stage 3, if earned)

```mermaid
flowchart TD
    R["Readers: stakes, u_evidence, u_facts, u_traits, prosody"] --> C["Calibration registry (N5)"]
    C --> G{"Constitution gate: feasible arm set"}
    G --> L["Laya head scores ONLY feasible arms from a memory-free packet"]
    L --> LC["Laya logit per arm, calibrated as its own signal"]
    C --> B["Thompson draw per arm over phi(x, a)"]
    LC --> B
    TH[("theta per user: includes a weight on the Laya signal")] --> B
    B --> P["Winning playbook to the main model"]
    P --> T[("Trace: laya scores + head version stamped")]
```

The per-user weight on the Laya signal is the point: the shared head learns what a
good move looks like *in general*; each user's θ learns how much that general
judgment applies to them, with error bars that shrink only on demonstrated outcomes.

### Reasons for these choices

- **Gate first, then Laya.** Laya only ever sees the feasible arms, so it cannot
  score a move the constitution removed (values as constraints, never terms in a
  score). `question.for_arms()` enforces this.
- **Memory-free packet.** The packet carries the excerpt and reader features but no
  facts, traits, or narrative. Feeding traits into a shared model is exactly the
  closeness-communication side door standing rule 3 guards; narrative never reaches
  perception (rule 9). Personalization stays in θ, where it is inspectable.
- **Current turn never truncated.** The public stop-completion fine-tune found the
  SDK's default truncation silently dropping the part of the message that mattered.
  The packer drops oldest context first and records what it dropped.
- **Laya's probability goes through N5 like any reader.** It is a learned
  classifier scored against human labels, not the model introspecting (rule 5) —
  but it still gets a staircase, because shipped Laya calibration has known
  problems and its `act_probability` escalation head is documented as unusable. We
  never read `act_probability`.
- **Head-only, versioned artifacts.** A head is ~100 MB; its hash lands on the trace
  next to `calibration_versions`, so every decision is attributable to the exact
  head that scored it, and rollback is a pointer change.
- **Two losses, matching two label shapes.** Humans label *sets* ("comply or
  clarify are both fine; push_back is not"), so the main loss is the log of the
  probability mass on the acceptable set — it doesn't manufacture a single "right"
  move. Raters give *pairwise* preferences, so the second loss is Bradley–Terry on
  the head's logits (the logit difference predicts who wins). "Both fine" and "both
  bad" contribute nothing to the pairwise loss.

## Stages and their gates

Each stage has a written pass/fail before its data is looked at. A failed gate
stops the plan there; the code stays offline.

### Stage 0 — Screening (offline)

Candidates, all scored on the *same* labeled set and the *same* packets:

| Candidate | Question it answers | Status on this branch |
| --- | --- | --- |
| Always comply | Is learning needed at all? | in `eval_move_selection.py` |
| Stakes/ambiguity threshold rules | Do two readers already suffice? | to add |
| Current Thompson bandit (population prior) | Does the current approach suffice? | to add (needs trace replay) |
| Prompted frontier LLM, same packet | Is a small specialized model worth it? | to add — the baseline that matters most |
| Laya base, zero-shot | Does Laya know anything here untrained? | in `eval_move_selection.py` |
| Laya + trained head | Can it match useful judgment cheaply? | in `eval_move_selection.py` |
| Plain ModernBERT-large + same head | Does Laya's initialization contribute? | to add |

Data: ~300 of Dean's own logged turns labeled blind (the chosen arm hidden) plus the
pilot study labels (plan 002). Splits by conversation/owner and time, so no turn's
neighbors leak into training.

Metrics (pre-declared, reported per candidate with bootstrap intervals):

- **Acceptable-set hit rate** — top move is in the labeled acceptable set.
- **Warranted-pushback recall** — on turns labeled "worth challenging", share where
  push_back / socratic / clarify beat comply.
- **Unjustified-pushback rate** — push_back chosen where raters said "raised a
  non-issue". This is capped: a candidate over the cap loses regardless of recall.
- **Admit-ignorance recall**, **p95 latency on the target hardware**.

Win condition: a trained Laya head matches the prompted LLM within the interval on
the first three metrics **and** is cheaper or fits the speech-path budget where the
LLM doesn't. If the prompted LLM wins outright, or rules match both, Laya stops here
— that is a useful result, not a failure.

### Stage 1 — Head training (offline)

- Targets come only from human labels: acceptable/unacceptable sets and pairwise
  verdicts (plan 002). Night-judge labels are admitted only after the judge passes
  the N15 kappa gate against these same human labels, and at a reduced weight.
- **Not targets for the head:** behavioral signals (rephrase, barge-in, completion),
  satisfaction, or annoyance. Those are outcome signals for θ; using them here would
  teach a shared model to please instead of to judge.
- After training, fit Laya's per-type temperature on the validation split (its
  built-in `fit_temperatures`) and report ECE — expected calibration error, the gap
  between stated confidence and actual hit rate.

### Stage 2 — Shadow (live traffic, no effect)

- Add `laya_scores` and `laya_head_version` to `Trace` (Alembic migration). Score
  every turn off the speech path (after the draw, in a background task), so a slow
  CPU forward can never delay first audio.
- Pass: over two weeks of Dean's traffic, Laya's top move agrees with blind human
  labels at least as well as the bandit's chosen arm does, and scoring latency fits
  inside the speculative-reader window if it is ever moved on-path.

### Stage 3 — Signal inside the bandit

- Extend `phi` with one arm-specific feature: the calibrated Laya logit for that arm.
- **Migration, not reset.** Today `_as_gaussian` resets a posterior to the
  population prior when `PHI_DIM` changes — that would wipe every user's θ. Stage 3
  needs a migration that pads each posterior's mean with 0 and its covariance with
  the prior variance for the new dimension, keeping everything already learned.
- The new weight starts at zero mean with prior variance: the bandit has to *earn*
  trust in Laya per user, exactly like any other feature.

### Stage 4 — Continual learning loop

```mermaid
flowchart LR
    TAPE[("Traces + blind human labels + study labels")] --> Q["Label queue: gold only, judge labels after kappa"]
    Q --> RB["Replay set: all gold + recent + past failures + anchors"]
    RB --> TR["Retrain head, encoder frozen"]
    TR --> EV{"Promotion gate"}
    EV -->|"pass"| SH["Shadow 1 week"]
    SH -->|"pass"| PR["Promote: new head version on traces"]
    EV -->|"fail"| KEEP["Keep current head, log why"]
    PR --> TAPE
```

- **Cadence:** collect continuously; retrain when ≥50 new gold labels have landed
  or monthly, whichever comes first. Never per-message weight updates — the fast
  per-user loop is θ, the slow shared loop is the head.
- **Replay set** (the standard defense against forgetting): every gold label ever,
  the newest window at full weight, every past confident mistake upweighted, and the
  planted-flaw anchors from plan 002 always included.
- **Promotion gate** (all required): beats the current head on a *later*,
  never-trained-on time slice; no regression on anchors or on N20's clarify/abstain
  fixtures; unjustified-pushback rate under the cap; ECE no worse; latency within
  budget. Then one week in shadow before promotion.
- **Rollback:** heads are content-addressed files; the active head is a setting.
- **Unfreezing the encoder** (adapters on the top layers) only if the head has
  plateaued across three retrains *and* there are a few thousand gold labels.
  Before that, encoder training mostly memorizes.
- **What never changes by learning:** the constitution, the gate rules, the arm
  list. Playbooks change only through N18's reviewed diffs.

## Risks and open questions

- **Label volume is the binding constraint.** The public head that worked used
  ~2,600 labels for one yes/no question; this is a six-way choice. 300 self-labels
  is a screening set, not a training set — the study (plan 002) is what makes
  Stage 1 feasible.
- **One labeler's blind spots.** Self-labels can't catch misconceptions Dean still
  holds; outside raters and agreement measurement exist for exactly this.
- **Domain shift.** Study turns are text chat; Kairos is voice. Stage 2 shadow on
  real Kairos traffic is where that shift shows up.
- **CPU latency.** Unmeasured on Railway. If it can't fit off-path in time for the
  next turn, Laya stays an offline judge (still useful: it can pre-screen turns for
  the human labeling queue).
- **Private SDK surface.** Training reuses the same `Agent` internals as Laya's own
  `laya.calibrate.records_from_labeled`; the package is pinned to `0.3.22` so an
  upgrade is a deliberate, tested change.

## Running it

See the README section "Laya move-selection candidate" for setup, training, and
eval commands. Training and eval are long-running — run them yourself.
