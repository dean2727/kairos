# kairos

A per-user, per-turn judgment layer for voice AI: before the model speaks, a constrained
contextual bandit picks the *move* (comply, clarify, push back, admit ignorance...),
learns each user's prices for those moves over time, and does it inside a constitution it
cannot rewrite.

See [MVP-PLAN.md](MVP-PLAN.md) for the full build plan and architecture.

## Layout

- `src/` — Next.js 15 frontend (bun, TypeScript strict, Tailwind, shadcn)
- `api/` — Python 3.12 backend (uv): Pipecat voice agent, decision layer, night shift,
  Alembic migrations
- `api/sensei/` — constitution, playbooks, rubrics (versioned markdown)
- `Research/` — the literature behind the design

## Setup

Prereqs: [bun](https://bun.sh), [uv](https://docs.astral.sh/uv/), Postgres 17 with the
[pgvector](https://github.com/pgvector/pgvector) extension.

```bash
cp .env.example .env      # then fill in keys; DATABASE_URL is required first
cd api && uv sync
cd ../src && bun install
```

### Database

```bash
createdb kairos_dev
cd api && uv run alembic upgrade head
```

Verify the repository round-trips every entity:

```bash
cd api && uv run python scripts/verify_repo.py
```

### Decision layer (Phase 1)

Each node has a standalone verification script — no live LLM or audio needed (readers use
an injected/mocked OpenRouter client). Run from `api/`:

```bash
cd api

# N3 — sensei corpus + loader: prints a deterministic content hash
uv run python -c "from kairos.sensei import load_corpus; c=load_corpus(); assert set(c.playbooks)==set(c.rubrics); print(c.content_hash)"

# N4 — async feature readers (tiered interpretation, stakes, prosody, timeout/degrade)
uv run python scripts/verify_readers.py

# N5 — calibration staircase (Identity/Platt/Isotonic swap)
uv run python scripts/verify_calibration.py

# N6 — constitution gate + Thompson-sampling bandit (uses kairos_dev if reachable,
# otherwise falls back to an in-memory fake repository)
uv run python scripts/verify_gate_bandit.py

# N7 — decision orchestrator: transcript in, decision + system prompt out,
# trace row written (same kairos_dev-or-fake fallback as N6)
uv run python scripts/verify_orchestrator.py
```

`verify_orchestrator.py` is the M1 milestone check: it logs the per-stage latency
breakdown (`corpus`/`readers`/`calibrate`/`draw`/`compile`/`total`), proves the winning
playbook and digest reach the system prompt while the narrative provably never reaches a
reader prompt, and reads the written trace row back through the repository. Like
`verify_readers.py`, its last case deliberately exercises the reader timeout, so two
`ERROR ... degraded to priors` tracebacks are expected there.

What to expect: each script logs one line per check and ends with an `all N* ... checks
passed` line, then exits 0. `verify_readers.py` intentionally logs two `ERROR ... degraded
to priors` lines with tracebacks while exercising the timeout path — that's expected, not a
failure. If any script raises `ModuleNotFoundError: No module named 'kairos'`, a `uv sync`
left the venv's editable-install `.pth` file hidden (macOS quirk); fix with:

```bash
chflags nohidden api/.venv/lib/python3.12/site-packages/*.pth
```

### Run

```bash
cd src && bun dev          # frontend at localhost:3000
```

(Agent service arrives in Phase 2 of the plan.)

## Development

- Python: `cd api && uv run ruff check . && uv run ruff format .`
- Frontend: `cd src && bun run build`
