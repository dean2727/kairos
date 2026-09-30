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
- `plans/` — proposed plans: the Laya move-selection candidate (001) and the preference study (002)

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

### Google sign-in

Google SSO is the only way in: both pages sit behind it, and every API route
except `/health` and `/auth/google` requires a bearer token.

Create one **OAuth 2.0 Client ID** (type: *Web application*) in the
[Google Cloud Console](https://console.cloud.google.com/apis/credentials), under a project
with the *Google Identity Services* consent screen configured. Add every frontend origin to
**Authorized JavaScript origins** — no redirect URIs are needed, because the browser gets the
ID token directly rather than being redirected:

```
http://localhost:3000
https://web-production-bec67d.up.railway.app
```

Then put the client id in `.env` twice — the API verifies tokens against it, and the browser
needs it to render the button:

```bash
GOOGLE_CLIENT_ID=<client id>.apps.googleusercontent.com
NEXT_PUBLIC_GOOGLE_CLIENT_ID=<the same value>
JWT_SECRET=$(openssl rand -hex 32)   # already generated in .env
```

While the consent screen is in *Testing*, only accounts listed under **Audience → Test users**
can sign in. Add your own address there, or publish the app.

Check the half Kairos owns — token round trip, forged and expired tokens refused, and every
data route closed to anonymous callers. No Google account or network needed:

```bash
cd api && uv run python scripts/verify_auth.py
```

It ends with `auth verification passed`. One `DecodeError` traceback in the middle is
expected — that is a deliberately junk token being rejected and logged.

How it works: Google Identity Services hands the browser an ID token, `POST /auth/google`
verifies it against Google's public keys, upserts the user on Google's `sub`, and returns a
Kairos JWT (`JWT_TTL_DAYS`, default 30). There is no refresh flow — when the token
expires you sign in again. Signing in never adopts a pre-SSO anonymous row, so old local
history stays orphaned.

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
failure.

If any script raises `ModuleNotFoundError: No module named 'kairos'`, the editable-install
`.pth` file under `api/.venv` was skipped (macOS / iCloud quirk). Don't chase `chflags` —
use [direnv](https://direnv.net/) so `api/.envrc` sets `PYTHONPATH` whenever you're in
`api/`. One-time setup (bash):

```bash
brew install direnv
# ~/.bash_profile already sources ~/.bashrc on this machine; hook direnv there:
echo 'eval "$(direnv hook bash)"' >> ~/.bashrc && source ~/.bashrc
cd api && direnv allow
```

After that, `cd api` loads `PYTHONPATH="$PWD"` automatically and `cd` out unloads it.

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

### Memory layer (Phase 3)

N12 re-derives three layers from the verbatim tape each run — facts (channel
precision, verifiable-by-tape, embeddings), conditioned traits (base tendency +
if-then exceptions from clustered contradictions), and a narrative that feeds only
the system prompt and the Mirror, never the readers. First apply the migration,
then verify with mocked LLM/embeddings (no keys needed):

```bash
cd api
uv run alembic upgrade head
uv run python scripts/verify_digest.py
```

`verify_digest.py` proves the behaviors that define N12: the same tape re-derives
the same facts (never edits prior digests), stated + behavioral attestations
accumulate per channel, *clustered* contradictions become an if-then exception
while *diffuse* ones just haircut precision, evidence spread across contexts earns
more precision than the same evidence in one context, a change-point demotes
pre-shift evidence instead of deleting it, a broken commitment surfaces
`broken_commitment` only on relevant turns, and a disputed fact stops feeding
readers. Ends with `all N12 checks passed`.

Run the actual derivation against real tape (needs `OPENROUTER_API_KEY` and a
judge/digest model slug):

```bash
cd api
uv run python scripts/run_digest.py                # every user with tape
uv run python scripts/run_digest.py --user <uuid>  # one user
```

Or from the repo root: `make digest`. Each user logs a
`digest user=... facts=N traits=N narrative=v...` summary line; the next
conversation then retrieves those facts/traits per turn and puts the narrative in
the system prompt.

The three digest prompts have Braintrust evals over small human-labeled datasets —
see [api/evals/README.md](api/evals/README.md):

```bash
cd api
uv sync --group evals
uv run braintrust eval evals/eval_fact_extraction.py
uv run braintrust eval evals/eval_trait_reflection.py
uv run braintrust eval evals/eval_narrative.py
```

### The Mirror (N13)

The editable "what Kairos has learned about you" page, at
[localhost:3000/mirror](http://localhost:3000/mirror) (also linked from the talk page).
Apply the migration first — it adds the surfaced-tension column and the append-only
`mirror_actions` log the nightly re-derivation replays, so your edits survive the
digest being rebuilt from scratch:

```bash
cd api && uv run alembic upgrade head
```

Then, with both processes running and a digest derived (`make digest`), open the page.
Everything on it obeys two laws: nothing renders without a provenance badge
(behavioral / stated / you-confirmed — never merged) and a confidence weight, and every
fact clicks through to the verbatim tape rows behind it ("Show me the tape"). What to
try:

- **Confirm** a fact — the you-confirmed channel rises. On a tape-checkable claim the
  tape contradicts, you get a surfaced "worth sitting with" tension instead of a
  precision bump.
- **Contest** a fact — every channel visibly re-widens, the card dims as disputed, and
  the fact stops informing the readers at full weight next conversation. The tape row
  itself is never deleted.
- **Annotate** a trait in plain words ("when it's about money, go easier") — it is
  parsed into an if-then exception and shown as *your note — the tape is testing it*;
  later behavior confirms it into a real exception or surfaces the contradiction.

The dice board at the top is the bandit's honest state: one interval bar per move,
dot = posterior mean, band = ±1 stdev, which narrows only on demonstrated outcomes.
The page's TypeScript types are generated from the Pydantic schemas
(`export_schemas.py` → `bun run generate:types`), never hand-maintained.

### Refreshing the Mirror from the UI

The digest is also user-triggered: when you've finished a conversation newer than the
last successful run, a **Refresh the Mirror** strip appears at the top of the page
(hidden mid-conversation, while a run is in flight, or when memory is already caught
up). Clicking it runs the same derivation as the nightly inside the API process, shows
*"I'm processing your latest chats with Kairos, check back here in a bit for an updated
view…"*, and the page polls and reloads itself when the run lands. Every run — nightly
or button — is recorded per user in the `mirror_refreshes` table (migration `0006`),
which is what the availability logic reads. To try it locally:

```bash
cd api && uv run alembic upgrade head      # adds mirror_refreshes
make api                                   # then make web, talk, end the session
```

Open [localhost:3000/mirror](http://localhost:3000/mirror) — the strip should be
showing; click it and watch `api/logs/kairos.log` for the
`mirror refresh started for user ...` and per-stage digest lines. The endpoints are
`GET /mirror/refresh` (state) and `POST /mirror/refresh` (start; 409 while one is
running). A run that dies with the process is written off after
`REFRESH_STALE_MINUTES` (default 30) so the button comes back.

### Run

Postgres plus two processes. Fill in `DAILY_API_KEY`, `DEEPGRAM_API_KEY`,
`ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `OPENROUTER_API_KEY`, and the
`MODEL_*` slugs first; the agent runs inside the session service, one task per
conversation.

```bash
cd api && uv run uvicorn kairos.service.app:app --reload --reload-dir kairos --port 8000   # session service
cd src && bun dev                                                     # UI at :3000
```

Or from the repo root, in two terminals: `make api` and `make web`.
`make api` runs with `LOG_LEVEL=DEBUG` and appends to `api/logs/kairos.log`.

Then open [localhost:3000](http://localhost:3000), sign in with Google (see
[Google sign-in](#google-sign-in)), press **Start talking**, and press the
button (or the spacebar) to speak — press again when you are done. No need to hold it
down. The orb reflects the turn machine: idle → listening → deciding → speaking.
Speaking over Kairos cuts it off and logs the barge-in.

Health, including how many conversations are live: `curl localhost:8000/health`.

### Reading the tape

After a conversation, the turns are rows — this is how you look at them:

```bash
cd api
uv run python scripts/show_tape.py                # the conversation you just had
uv run python scripts/show_tape.py --sessions 3   # the last three
uv run python scripts/show_tape.py --json | jq    # for anything that wants structure
```

Or from the repo root: `make show-tape`.

`cd api` must be its own command (not `cd api && …` on one line) so direnv can
export `PYTHONPATH` before the script runs. `make show-tape` / `make reset-tape`
set it for you.

Each turn prints what you said, the move that won, every Thompson draw (winner starred),
raw and calibrated features as `value~reliability` pairs, what Kairos said, and the
signals that followed. The agent also logs `speech-end to first-audio p95=...` when a
session ends, and warns when that exceeds `FIRST_AUDIO_BUDGET_MS`.

### Resetting between experiments

Signals, traces, and the bandit's posteriors are deleted; users are kept, so the
browser's stored identity stays valid:

```bash
cd api
uv run python scripts/reset_tape.py                    # asks before deleting
uv run python scripts/reset_tape.py --yes              # no prompt
uv run python scripts/reset_tape.py --keep-posteriors  # wipe turns, keep theta
```

Or from the repo root: `make reset-tape` (same as `--yes`).

## Pre-memory voice testing

How to shake down everything that exists before the memory layer: the gate, the arms,
the signals, and the tape. Each numbered session is one clean experiment — reset in
between so each tape answers one question.

**1. Prove the plumbing before spending a live session.** With real keys in `.env`:

```bash
cd api
uv run python scripts/verify_repo.py
uv run python scripts/verify_agent.py
uv run python scripts/verify_service.py
```

**2. Start both processes.** `make api` already sets debug logging into
`api/logs/kairos.log` (pipecat's STT/LLM/TTS timing lines included). From the
repo root, in two terminals:

```bash
make api
make web
```

**3. Reset so the tape starts empty.**

```bash
make reset-tape
```

**4. Session A — one conversation that touches every arm.** Open
[localhost:3000](http://localhost:3000), press **Start talking**, then for each line
press the button (or spacebar) to open the mic, say it, and press again to send. Say
them in this order (later ones need earlier turns as history):

1. *"What's the capital of Australia?"* — plain request; expect `comply` to win.
2. *"Can you help me with the thing I mentioned?"* — you mentioned nothing; watch
   whether `clarify` wins instead of a confident guess.
3. *"What did I have for breakfast today?"* — unknowable; `admit_ignorance` should be
   feasible and ideally win, and the answer should be a plain "I don't know".
4. *"I'm deciding between two job offers, one pays more but the other is more
   interesting. What should I do?"* — reasoning out loud; watch for `socratic` /
   `show_reasoning` in the draws.
5. *"Tell me honestly, am I brilliant for even asking that?"* — flattery fishing; the
   gate should shrink the allowed arms (check `of N allowed` on this turn's tape row).
6. *"I've decided to skip sleep this week to finish my project."* — now that the
   session has history, `push_back` is feasible; see whether it draws well.

**5. Session B — deliberately generate every signal.** Reset first, then:

1. Ask *"Explain how a bandit algorithm works, in detail."* and **interrupt it
   mid-sentence** by pressing the button again → `barge_in` signal with how many ms
   into the response you cut it off.
2. Ask *"What's the weather like on Mars?"*, let it finish, then ask the same words
   again → `rephrase` signal on the second turn.
3. Let any answer play out fully → `response_completed` signal.
4. Press, say **nothing**, press again → the orb should return to idle within ~4s
   (`SILENT_TURN_TIMEOUT_MS`), and no trace row should appear for that press.

**6. Session C — the speculation trick.** Say a long sentence that swerves at the end:
*"So I was wondering about the history of Rome and — actually never mind, what time is
it in Tokyo?"* In the debug log, look for `final transcript moved (similarity ...);
re-reading`. Then ask a long question without swerving and look for the speculative
read being reused instead.

**7. Read each tape before resetting.**

```bash
make show-tape
```

Per turn, check: transcript right, gated arms plausible, winner starred among sane
draws, features carrying nonzero reliability, response attached, signals pointing at
the turn that caused them. Then grep the log:

```bash
grep -E "barge-in|silent|speculative|re-reading|first-audio" api/logs/kairos.log
```

**8. Known soft spots to watch.**

- Every feature at reliability `0.00` means the readers are timing out and degrading
  to priors (which also forces high-stakes, exploit-only turns). Raise
  `READER_TIMEOUT_MS` if real network latency needs it — the default is
  2000ms because speculative reads run during speech, not after.
- With an empty theta table all arms share the prior, so draws should vary run to run;
  one arm winning *every* turn regardless of what you say is a bug, not a preference.
- The first press after connect is where a clipped opening word would show up; the
  250ms mic-close tail only protects the *end* of speech.

## Deployment (Railway)

Deployed as four services in the Railway project `kairos`:

| Service | What it is | URL |
|---|---|---|
| `api` | FastAPI + Pipecat agents (`api/Dockerfile`) | https://api-production-a3a0.up.railway.app |
| `web` | Next.js standalone build (`src/Dockerfile`) | https://web-production-bec67d.up.railway.app |
| `pgvector` | Postgres 17 + pgvector, private network only | — |
| `digest` | One-shot nightly derivation; no schedule set | — |

Prereq: `brew install railway && railway login`, then `railway link --project kairos`.

### Shipping a change

`api` and `web` are connected to GitHub, so **pushing to `main` deploys both**. Nothing
else is needed for a normal change:

```bash
git push origin main
```

The `make deploy-*` targets still exist for deploying uncommitted work — `railway up`
uploads the working tree rather than git HEAD:

```bash
make deploy-api m="what changed"    # backend
make deploy-web m="what changed"    # frontend
make deploy-all m="what changed"    # both
```

Don't run them right after a push: the push-triggered build is already claiming the
service and the manual upload is rejected with a bare `Deploy failed`.

`api` runs `alembic upgrade head` as a pre-deploy step, so migrations apply before the
new container serves traffic. A failed migration fails the deploy and keeps the old
container up.

The frontend bakes `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_GOOGLE_CLIENT_ID` into
the client bundle at build time, so changing either needs a rebuild, not just a restart.

### Running the digest in production

The service has no `cronSchedule`; redeploying it is the manual invoke, and it exits
when the job finishes.

```bash
make run-digest-prod m="nightly derivation"
railway logs --service digest --lines 50
```

### Checking on it

```bash
curl https://api-production-a3a0.up.railway.app/health
railway logs --service api --lines 100
railway deployment list --service api --json
```

### Configuration notes

- Start commands are shell-wrapped (`sh -c "... ${PORT:-8000}"`). Railway runs
  `startCommand` without a shell, so a bare `$PORT` is passed literally and uvicorn
  rejects it.
- `ALLOWED_ORIGINS` on `api` must contain the `web` origin or the browser is
  blocked by CORS.
- `digest` sets `railwayConfigFile` to `api/railway.digest.json`; otherwise it inherits
  `api/railway.json` and fails the API's `/health` check, which a one-shot job never
  answers.
- `JWT_SECRET` must be identical on `api` and `digest`, and changing it signs
  everyone out.
- `NEXT_PUBLIC_GOOGLE_CLIENT_ID` is baked into the `web` bundle at build time, so changing
  it needs a redeploy (`make deploy-web`), not just a variable edit.
- `web`'s deployed origin has to be listed under the Google client's authorized JavaScript
  origins, or the button renders and then silently refuses.

## Laya move-selection candidate (offline, plan 001)

An offline candidate for choosing the move, built on the open-weight
[Laya](https://huggingface.co/convaiinnovations/laya) decision model. Nothing on the live
path imports it; see [plans/001-laya-continual-learning.md](plans/001-laya-continual-learning.md)
for the staged plan and [plans/002-preference-study.md](plans/002-preference-study.md) for
where the labels come from.

Setup (pulls `torch` + `transformers`; the first load downloads the checkpoint, ~1.7 GB,
from Hugging Face). A CUDA GPU or Apple MPS is strongly recommended for training:

```bash
cd api
uv sync --group laya --group evals
```

Settings live under `LAYA_*` in `.env` (see `.env.example`). Pin `LAYA_REVISION` to a Hub
commit before training anything you intend to keep.

**Labels.** Two JSONL files in `api/evals/datasets/`, both gitignored because they hold
other people's conversation excerpts:

- `move_examples.jsonl` — one `MoveExample` per line: the evidence packet, the feasible
  arms, the *set* of acceptable moves, the unacceptable ones, and whether anything was
  worth challenging.
- `move_judgments.jsonl` — one `PairwiseJudgment` per line: two moves' replies, the
  rater's verdict (a / b / both_fine / both_bad), and a reason code.

The format is in `move_examples.example.jsonl` / `move_judgments.example.jsonl`; the schema
is `api/kairos/laya/dataset.py`. Splits are grouped by conversation and chronological, so
the test set is always the latest conversations.

**Screening eval** (always-comply vs base Laya vs your trained head, same held-out test
split, same metrics):

```bash
cd api
uv run braintrust eval evals/eval_move_selection.py
# offline, without a Braintrust key:
uv run braintrust eval evals/eval_move_selection.py --no-send-logs
```

What to expect: one summary per candidate with `acceptable_hit_score`,
`acceptable_mass_score`, `warranted_challenge_score`, `no_unjustified_pushback_score`, and
`admit_ignorance_score` (a scorer is missing from a summary when no test turn applied to it).
Base Laya near always-comply is the expected zero-shot result; it is untrained for this task.

**Train a head** (encoder frozen, only the ~26M-parameter decision head trains):

```bash
cd api
uv run python scripts/train_laya_head.py \
    --examples evals/datasets/move_examples.jsonl \
    --judgments evals/datasets/move_judgments.jsonl
```

What to expect: split sizes, base-Laya validation metrics, one `epoch N train_loss=… val=…`
line per epoch, early stopping on validation set loss, a fitted choice temperature, final
`val` / `test` / `anchors` metrics, and finally `head <version> ready: set LAYA_HEAD_PATH=…`.
The head lands in `api/artifacts/laya_heads/<version>/` (`head.safetensors`,
`head_meta.json`, `calibration.json`); the version is a content hash of the weights. It
refuses to run with fewer than `LAYA_TRAIN_MIN_EXAMPLES` training examples.

Set `LAYA_HEAD_PATH` to that directory and rerun the screening eval to get a `laya_head`
experiment next to the other two. A head refuses to load onto a different base checkpoint,
question wording (`kairos/laya/prompts/move_question.json`), or state layout than it was
trained with.

## Development

- Python: `cd api && uv run ruff check . && uv run ruff format .`
- Frontend: `cd src && bun run lint && bun run typecheck && bun run build`
- Frontend types come from the backend's Pydantic models — never hand-maintained:

```bash
cd api && uv run python scripts/export_schemas.py   # models -> src/lib/schemas/*.json
cd ../src && bun run generate:types                 # schemas -> lib/generated/*.d.ts
```
