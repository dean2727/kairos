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

## Move-selection screening (plan 001)

`eval_move_selection.py` is separate from the memory evals: it scores move-selection
candidates (always-comply, base Laya, a trained Laya head) on the held-out split of
`datasets/move_examples.jsonl` with the pre-declared metrics in
`kairos/laya/metrics.py`, in the `kairos-move-selection` project. It needs
`uv sync --group laya --group evals`. The label files are gitignored (they hold other
people's conversation excerpts); see the `*.example.jsonl` files for the format and the
root README section "Laya move-selection candidate" for commands.

