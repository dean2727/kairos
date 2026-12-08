# Memory-layer evals

Braintrust evals for the three LLM-backed functions in the N12 digest:

| Eval | Prompt under test | Scorer |
| --- | --- | --- |
| `eval_fact_extraction.py` | `kairos/memory/prompts/fact_extraction.md` | `fact_recall` — share of labeled claims extracted with the right channel / commitment status |
| `eval_trait_reflection.py` | `kairos/memory/prompts/trait_reflection.md` | `trait_fidelity` — labeled tendencies proposed with enough congruent evidence, contradictions reported rather than averaged away |
| `eval_narrative.py` | `kairos/memory/prompts/narrative.md` | `narrative_quality` — must-mention coverage, gated on the word budget and non-empty citations |

Each eval runs the **real prompt file** through the **real digest client** — same
deterministic settings as the nightly job (temperature 0, fixed seed) — against a
small human-labeled JSONL dataset in `datasets/`. Scorers are deterministic
matchers, not LLM judges.

## Running

Requires `OPENROUTER_API_KEY` (+ a digest/judge model slug) and
`BRAINTRUST_API_KEY` in the environment (`.env` at the repo root).

```bash
cd api
uv sync --group evals
uv run braintrust eval evals/eval_fact_extraction.py
uv run braintrust eval evals/eval_trait_reflection.py
uv run braintrust eval evals/eval_narrative.py
```

Each run prints a Braintrust experiment URL; scores land in the
`kairos-memory` project.

## Growing the datasets

Datasets are line-delimited JSON, one labeled example per line, each with
`input` (what the prompt template is formatted with) and `expected` (what the
scorer checks). Add rows from real tape excerpts as failure modes show up —
especially cases where a contradiction should become an exception, or where a
commitment should be attested `broken`.

## Hold or answer (`hold_silence`)

`eval_hold_silence.py` checks the decision layer's choice at the end of a robot turn:
hold silence (the person was mid-thought) or answer. Each row in
`datasets/hold_silence.jsonl` is the words said before a pause and a hand label. The
task runs the real readers once per row, then draws the move `HOLD_EVAL_DRAWS` times
with fixed seeds; the score is how often the draw agrees with the label.

```bash
cd api
uv run braintrust eval evals/eval_hold_silence.py                         # population prior
HOLD_EVAL_USER_ID=<your-user-uuid> uv run braintrust eval evals/eval_hold_silence.py
```

The first eight rows are drafts (`"labeled_by": "draft"`). Replace them with real pause
moments from your own tape: `show_tape.py` marks holds as `— (held silence)`, and the
rows after them show whether you went on.

