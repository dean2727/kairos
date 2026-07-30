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

### Voice loop (Phase 2)

Same shape as Phase 1: standalone scripts, no keys and no audio needed. Run from `api/`:

```bash
cd api

# N8/N9 — turn-taking and the decision layer on the speech path
uv run python scripts/verify_agent.py

# N11 — session service: identity, room provisioning, agent spawn, trace logging
uv run python scripts/verify_service.py
```

`verify_agent.py` proves the things that fail silently otherwise: Deepgram is configured
for measurement rather than readability (`filler_words` reaches the connect query, smart
formatting off), a disfluent utterance yields a nonzero filler count while a clean one
yields zero, unmeasured prosody stays `None` instead of becoming a zero that looks like
data, push-to-talk drives the turn boundaries, a barge-in broadcasts an interruption and
writes the friction signal, a turn that transcribes to nothing releases the UI, the
speculative read is reused when the final transcript did not move and re-fired when it
did, and the winning playbook reaches the model as a system-instruction delta *before*
dispatch. Look for `reuse beats a cold read (1ms vs 122ms)` — that gap is the latency
trick working.

`verify_service.py` runs the HTTP endpoints against fake Daily/agent/repository
collaborators: a first visit mints an identity and later visits reuse it, `POST /sessions`
returns a room with two tokens and spawns exactly one agent, a Daily outage surfaces as
503 rather than a hang, and one turn's row comes back with its response attached and its
in-session signals (barge-in, rephrase, completion, first-audio) pointing at it.

Both end with `all N* checks passed` and exit 0.

### Run

Postgres plus two processes. Fill in `DAILY_API_KEY`, `DEEPGRAM_API_KEY`,
`ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `OPENROUTER_API_KEY`, and the
`KAIROS_MODEL_*` slugs first; the agent runs inside the session service, one task per
conversation.

```bash
cd api && uv run uvicorn kairos.service.app:app --reload --port 8000   # session service
cd src && bun dev                                                     # UI at :3000
```

Then open [localhost:3000](http://localhost:3000), press **Start talking**, and hold the
button (or the spacebar) to speak. The orb reflects the turn machine: idle → listening →
deciding → speaking. Speaking over Kairos cuts it off and logs the barge-in.

Health, including how many conversations are live: `curl localhost:8000/health`.

### Reading the tape

After a conversation, the turns are rows — this is how you look at them:

```bash
cd api
uv run python scripts/show_tape.py                # the conversation you just had
uv run python scripts/show_tape.py --sessions 3   # the last three
uv run python scripts/show_tape.py --json | jq    # for anything that wants structure
```

Each turn prints what you said, the move that won, every Thompson draw (winner starred),
raw and calibrated features as `value~reliability` pairs, what Kairos said, and the
signals that followed. The agent also logs `speech-end to first-audio p95=...` when a
session ends, and warns when that exceeds `KAIROS_FIRST_AUDIO_BUDGET_MS`.

## Development

- Python: `cd api && uv run ruff check . && uv run ruff format .`
- Frontend: `cd src && bun run lint && bun run typecheck && bun run build`
- Frontend types come from the backend's Pydantic models — never hand-maintained:

```bash
cd api && uv run python scripts/export_schemas.py   # models -> src/lib/schemas/*.json
cd ../src && bun run generate:types                 # schemas -> lib/generated/*.d.ts
```
