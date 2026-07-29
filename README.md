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

### Run

```bash
cd src && bun dev          # frontend at localhost:3000
```

(Agent service arrives in Phase 2 of the plan.)

## Development

- Python: `cd api && uv run ruff check . && uv run ruff format .`
- Frontend: `cd src && bun run build`
