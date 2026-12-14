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

### Google sign-in

Google SSO is the only way in: both pages sit behind it, and every API route
except `/health` and `/auth/google` requires a bearer token.

Create one **OAuth 2.0 Client ID** (type: *Web application*) in the
[Google Cloud Console](https://console.cloud.google.com/apis/credentials), under a project
with the *Google Identity Services* consent screen configured. Add every frontend origin to
**Authorized JavaScript origins** — no redirect URIs are needed, because the browser gets the
ID token directly rather than being redirected:

```
http://localhost
http://localhost:3000
https://web-production-bec67d.up.railway.app
```

Google asks for both `http://localhost` and `http://localhost:<port>` for local use. Open
the app at exactly `http://localhost:3000`: `127.0.0.1` or the machine's network address is
a different origin, and sign-in fails there with `Error 400: origin_mismatch`. A change to
the list can take a few minutes to apply.

Then put the client id in `.env` twice — the API verifies tokens against it, and the browser
needs it to render the button:

```bash
GOOGLE_CLIENT_ID=<client id>.apps.googleusercontent.com
NEXT_PUBLIC_GOOGLE_CLIENT_ID=<the same value>
JWT_SECRET=$(openssl rand -hex 32)   # already generated in .env
```

While the consent screen is in *Testing*, only accounts listed under **Audience → Test users**
can sign in. Add your own address there, or publish the app.

`ALLOWED_EMAILS` is Kairos's own gate on top of Google's: a JSON list of the only accounts
that may sign in or use a token. Empty admits any account Google lets through. Set it
wherever a session can read private sources (`CONTEXT_SOURCES=true`):

```bash
ALLOWED_EMAILS=["you@example.com"]
```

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
breakdown (`corpus`/`readers`/`calibrate`/`gate`/`draw`/`compile`/`total`), proves the winning
playbook and digest reach the system prompt while the narrative provably never reaches a
reader prompt, and reads the written trace row back through the repository. Like
`verify_readers.py`, its last case deliberately exercises the reader timeout, so two
`ERROR ... degraded to priors` tracebacks are expected there.

What to expect: each script logs one line per check and ends with an `all N* ... checks
passed` line, then exits 0. `verify_readers.py` intentionally logs two `ERROR ... degraded
to priors` lines with tracebacks while exercising the timeout path — that's expected, not a
failure.

#### Decision-layer latency on status questions

How many ms the decision layer adds to a plain status question ("what is the agent in the
kairos worktree doing"). Runs the 20 questions in `api/scripts/data/status_questions_v1.txt`
through the voice path's memory retrieval + `decide(..., persist=False)` with **live**
OpenRouter reader calls, 3 runs each, after one unrecorded warm-up. Nothing is written to
the tape. Needs `kairos_dev` Postgres and the OpenRouter env vars; takes a few minutes.

```bash
cd api
uv run python scripts/measure_decision_latency.py --user-id <your-user-uuid>  # with your memory
uv run python scripts/measure_decision_latency.py                             # memory-free
uv run python scripts/measure_decision_latency.py --runs 5 --questions scripts/data/<file>.txt
```

It logs one `qNN run N end_to_end=... readers=... arm=... degraded=... tokens=...` line per
run, then a `per question` block (decide total, median / worst) and a `per stage` table with
median and worst ms for `memory`, `corpus`, `readers`, `calibrate`, `gate`, `draw`, `compile`,
`total` (decide() alone) and `end_to_end` (memory + decide). It finishes with
per-reader token medians and a count of degraded runs. `readers` dominates. If it sits near
`READER_TIMEOUT_MS`, check the degraded count: those runs fell back to priors.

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

### Re-ask candidates for hand-labeling (plan 003, spike S6)

`find_reasks.py` reads `~/.claude-mem/claude-mem.db` read-only, keeps prompts that
look like questions rather than instructions, embeds them with `EMBEDDING_MODEL`
(bge-small), and writes the 50 most similar pairs asked more than three days apart
in two different sessions. The store holds many prompts twice, so repeats inside
one session are collapsed and sessions that copy an earlier one are dropped first.
sentence-transformers is not a project dependency (it pulls in torch), so `--with`
adds it for this run only:

```bash
cd api
PYTHONPATH=$PWD uv run --with sentence-transformers python scripts/find_reasks.py
```

Output: `api/data/reask_pairs.csv` (gitignored: it holds verbatim prompts). Fill
the empty `label` column with one of `recall_gap`, `deepening`, `verification`,
`context_reestablishment`, `operational_lookup` (plan 003 §7.1). Thresholds and
the question filter's length bounds are `REASK_*` in `.env.example`.

### Tools on the speech path (plan 003, G1)

Kairos can look things up while it talks. Every tool is read-only. A lookup reaches a
reply in one of three ways, by how long it takes:

| Path | When | What you hear |
| --- | --- | --- |
| Up front | The words alone say what to read | The answer, with no tool call: the read ran alongside the readers |
| Quick (about 1 s) | The model calls a quick tool | "One sec.", then the answer |
| Slow (seconds to minutes) | The model calls a slow tool | "Looking into it…", the conversation carries on, and the result is reported when it lands |

A slow result gets a decision of its own: a trace row with `decision_kind = async_result`,
a neutral reporting instruction, and no move drawn. If you are speaking when it lands, the
reply to what you said carries it instead.

No real source exists yet (that is G2, the context broker). `TOOLS_DEV=true` offers two
fake tools that return fixed sentences, so each path can be tried by voice. The new
`traces.decision_kind` column needs the migration first:

```bash
cd api && uv run alembic upgrade head
```

```bash
TOOLS_DEV=true make api
```

```bash
grep '\[lookup\]' api/logs/kairos.log
```

With the web client running (`make web`), say each of these and listen:

1. "What's the test status?" The answer names the blue build with no "One sec." first.
   The log shows `read up front: ['quick_test_lookup']`.
2. "Run the quick test lookup." You hear "One sec.", then the blue build.
3. "Run the slow test lookup." You hear "Looking into it…". Twenty seconds later, without
   being asked, Kairos says the red build failed on step three. The log shows
   `reporting slow_test_lookup:… as its own decision`, then `the turn's instruction is back
   in force`.
4. "Run the slow test lookup", then hold the mic open across the twenty seconds and say
   something. Kairos answers you and gives the red build in the same reply. The log shows
   `result(s) landed while the person was speaking`.

`make show-tape` marks the reports from step 3 with `[async_result]`. Acknowledgment
wording, timeouts and the up-front budget are `TOOL_*` in `.env.example`.

### Real sources (plan 003, G2)

With `CONTEXT_SOURCES=true`, Kairos can read your workspace on this Mac through four
tools. All are read-only, all say where an answer came from and how old it is, and
everything they return is stripped of anything shaped like a key or token first.

| Tool | Reads | Answers |
| --- | --- | --- |
| `agent_status` | Orca terminals | "What is that agent doing?", "Is it done?" |
| `recent_work` | git and the agents' session transcripts (Claude Code, Codex) | "What did I do yesterday?", "Did that get pushed?", "Catch me up" |
| `search_memory` | The agents' own chats (original text), then Claude Mem's summaries, both ranked by Kairos | "How are we doing with X?", "What did we decide about X?", "Where did we land on Y?" |
| `read_chat` | One agent message, whole | "What's in that list?", "What are the 15 minutes of manual work?" |

Chats are read from every Claude profile on the Mac: `~/.claude/projects` and any
`~/.claude-<name>/projects`, such as a second account's profile. Set
`CONTEXT_CLAUDE_TRANSCRIPTS_DIRS` to add other folders. A chat search reads only the
end of the newest 20 files from the last 14 days (16 MB each, skipping tool output
unread), so it stays well under a second.

Chat results show excerpts. Each excerpt carries a short ref (`m3`), and `read_chat`
takes the ref back and returns that exact message whole, so a follow-up such as "what's
on that list?" is answered from the agent's own words rather than a guess.

Read-only is enforced in one place, [runner.py](api/kairos/context/runner.py): only
`orca terminal list`, `orca terminal read`, `orca worktree list`, `orca agent list`,
`orca agent read`, `git log` and `git status` can be run, with arguments of fixed shapes.
`orca terminal send`, a `git` write, or an unlisted flag is refused before any process
starts. Claude Mem's database is opened read-only. The one write, `orca agent send` for
continuing a chat (below), has its own function there and is off unless you turn it on.

The sources only exist on the Mac, so this stays off on Railway.

```bash
CONTEXT_SOURCES=true make api
```

```bash
grep '\[lookup\]\|context sources\|redacted' api/logs/kairos.log | tail -30
```

Things to say, with the web client running (`make web`):

1. "What are my agents doing?" You hear "One sec.", then each live terminal: project,
   agent, and whether it is working, finished or unclear.
2. "What did I do in Kairos today?" You hear today's commits and how recent agent
   sessions ended.
3. "Where did we land on the wake word in Kairos?" You hear a decision from Claude Mem,
   described as a summary, with its age.
4. "In zero to twenty, how are we doing with the Notion hub?" You hear what the coding
   agent last reported about it in its chat, with how long ago, in two or three sentences.
5. Then "what's left for me to do?" Kairos reads that report whole and gives you its
   list. It says it can't see something rather than filling the gap.

### Continuing an agent's chat

With `CONTEXT_CHAT_SEND=true` as well, Kairos can answer an Orca chat for you. When you
reply to something an agent asked, Kairos finds that chat, reads the agent's latest
message whole, tells you which chat it will go to, and asks you about everything else
that message is still waiting on, so the agent gets it all in one turn. Answer them, or
say "just send it". The message goes through `orca agent send` as if you typed it; a busy
chat queues it behind its current turn.

Kairos cannot send in the same turn it drafts: you must have spoken after hearing where
the message goes. Only Orca chats can be messaged, not agents in a plain terminal.

```bash
CONTEXT_SOURCES=true CONTEXT_CHAT_SEND=true make api
```

```bash
grep 'continue_chat\|orca refused' api/logs/kairos.log | tail -20
```

Things to say:

1. "What did Claude do today on CareKind cry detection?" You hear the report and the
   decisions it left for you.
2. "Tell it the consent wording should say audio is processed in the cloud." You hear
   which chat it goes to, then the other open decisions, and "settle those too, or send
   it as is?"
3. Answer them, or say "just send it". You hear it was sent, and the message appears in
   that chat in Orca, with the agent starting on it.

### Knowing which project you mean (plan 003, G3)

You rarely name the project. With the context sources on, Kairos works it out before the
turn is decided, with no model call:

| Evidence | Example | Weight |
| --- | --- | --- |
| The project is named, or an alias of it | "in care kind" | 1.0 |
| One of its people is named | a colleague's name | 0.9 |
| One of its keywords is said | "the bandit" | 0.6 |
| The conversation was already about it | the turn before named it | 0.4 |
| Its terminals were active recently | output in the last 30 minutes | up to 0.3 |

What it does with the result depends on the lead the top project has over the next
(`CONTEXT_RESOLVER_ASK_MARGIN`): a clear lead reads that project; a close call reads
both; no candidate, or a question that names only a time ("what did I do yesterday"),
covers every project. Every lookup says which project it covered and why, so a wrong
read costs you one word of correction.

Three more things come with it:

- **Up-front reads.** When the words alone say what to read ("is it done yet", "what did
  I do yesterday", "where did we land on…"), the read starts alongside the readers and is
  in the reply with no tool call and no "One sec.".
- **A focus snapshot.** Which projects have recently active terminals, refreshed while
  you speak and placed in the prompt.
- **A context reader tier.** The interpretation readers run once more with that context,
  between the turn alone and your facts. It adds `u_context` and `gap_context` to the
  trace and costs one more reader call per turn; `CONTEXT_READER_TIER=false` turns it off.
  The trace also gets `project_confidence`, for the night shift to learn from later.

The project registry lives at `~/.kairos/registry.toml`, outside this repository because
it names real people. Edit it to add a project, an alias, a person, or a keyword; projects
Orca knows and the file does not are discovered on their own. Speech-to-text spells names
its own way, so list the spellings it is likely to produce.

```bash
CONTEXT_SOURCES=true make api
```

```bash
grep 'project read\|\[lookup\] read up front' api/logs/kairos.log | tail -20
```

Things to say:

1. A question naming one of your people ("what did … want again?"). The log shows
   `project read: This is most likely about <project> (<name> was named)`, and the answer
   says which project it looked in.
2. Then "is it done yet?" The read carries over to the same project.
3. "What did I do yesterday?" The answer covers every project.

### On the phone (Tailscale)

Kairos with the context sources has to run on the Mac, where the sources are. The phone
reaches it over [Tailscale](https://tailscale.com), a private network between your own
devices, so nothing is exposed to the public internet. Phone browsers only give the
microphone to HTTPS pages, and Tailscale provides the certificate.

The page calls the API through `/backend`, a same-origin path the web server forwards to
`API_PROXY_TARGET`, so it works from whatever address it is served at.

One-time setup:

1. Install Tailscale on the Mac and the phone and sign in to the same account on both.
2. In the Tailscale admin console, under DNS, turn on MagicDNS and HTTPS Certificates.
3. Put the page on the tailnet (it prints the address, `https://<mac>.<tailnet>.ts.net`):

   ```bash
   tailscale serve --bg 3000
   ```

4. Add that address to the Google OAuth client's **Authorized JavaScript origins**.
5. In `.env`: `NEXT_PUBLIC_API_URL=/backend`, `DEV_ALLOWED_ORIGINS=*.ts.net`, and
   `ALLOWED_EMAILS` set to your own account.

Each time, with the Mac awake and Orca open:

```bash
CONTEXT_SOURCES=true make api
```

```bash
make web
```

On the phone, with Tailscale on, open the address in Safari, sign in, and use Share → Add
to Home Screen (or a Shortcut with "Open URL") for one-tap access.

### Conversation history, and continuing one

A conversation now lasts until you end it. The agent no longer ends a session after five
minutes of silence (`SESSION_IDLE_TIMEOUT_S=0`; a number of seconds brings the timeout
back). It still ends when you press **End conversation**, close the page, or lose the
connection.

**History** (top left of the voice page) opens a side panel of your past conversations,
newest first, each titled by the first thing you said. Open one to read the dialogue, and
press **Continue by voice** to pick it up: the new turns join the same conversation on the
tape, and Kairos is given its last `RESUME_MAX_TURNS` turns back so it knows what was said.
A conversation that is running cannot be continued a second time, and you have to end the
current one before continuing another.

Behind it: `GET /conversations`, `GET /conversations/{session_id}`, and an optional
`resume_session_id` on `POST /sessions`. All three only ever see the caller's own rows.

Nothing to migrate. To try it, restart both servers and reload the page:

```bash
CONTEXT_SOURCES=true make api
```

```bash
make web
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
[Google sign-in](#google-sign-in)), press **Start talking**, and talk. The orb reflects
the turn machine: idle → listening → deciding → speaking. Speaking over Kairos cuts it
off and logs the barge-in.

### Hands-free, or push-to-talk

Hands-free is the default. The mic stays on for the whole conversation; Kairos opens
your turn when it hears speech and ends it when you sound finished (the session is
opened with `turn_mode: "open_mic"`). The button and the spacebar mute and unmute.
Muted, the mic is off in the browser, so nothing reaches Kairos.

- **Auto-mute.** After `OPEN_MIC_AUTO_MUTE_S` (3 minutes) with nothing said, the page
  mutes itself and says so. A conversation never ends on its own, so this is what stops
  a forgotten tab from listening. `0` turns it off.
- **Between turns nothing is transcribed.** Audio is held back from Deepgram until
  speech starts, then sent from `OPEN_MIC_PREROLL_MS` (500 ms) before that point so the
  first word is whole.
- **Push to talk** is a switch under **Start talking**, off by default and remembered
  in this browser. On, the mic opens only when you press the button (or the spacebar)
  and you press again when you are done. It applies from the next conversation you
  start.
- An open mic hears everyone. Another voice in the room, a call, or a video becomes a
  turn; mute, or switch push-to-talk on, when that matters.

To check that speech opens a turn without losing its first word (macOS `say`, no
network):

```bash
cd api && uv run python scripts/verify_auto_turn.py --open-mic
```

You should see `turn opened ...ms after the speech began; audio sent on from ...ms
before it`, then the turn ending a few hundred milliseconds after the speech.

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

## Reachy Mini (desk robot)

Reachy talks to the Kairos running on your Mac, over the home Wi-Fi.

### A token for the robot

The robot signs in with a device token. It can open and continue conversations for
one account, and every other route refuses it. Sign in on the web page once first, so
the account exists, then on the Mac:

```bash
cd api && uv run python scripts/mint_device_token.py --email you@example.com
```

The token is the only line on stdout. It lasts `DEVICE_JWT_TTL_DAYS` (365). To revoke
every device token at once, rotate `JWT_SECRET` (this also signs every browser out).

### Serving the API on the LAN

`make api` listens on `127.0.0.1` only. For the robot, listen on the LAN:

```bash
API_HOST=0.0.0.0 CONTEXT_SOURCES=true make api
```

### Kairos ends the robot's turns

The robot opens sessions with `turn_mode: "auto"`. It only opens turns; Kairos closes
them when you sound finished (Silero finds the pause, Smart Turn v3 judges it). A
pause that sounds unfinished is held open up to `SMART_TURN_STOP_S`. The web page's
hands-free mode ends turns the same way, and opens them too (see
[Hands-free, or push-to-talk](#hands-free-or-push-to-talk)).

Cutting in: a new turn cancels a reply that is still being prepared, not only one being
spoken. The robot opens turns over a reply with `wait_for_words`, so the reply carries
on through a cough or its own echo and stops at your first real word.

To time the end of a turn on your Mac (macOS `say` speaks the sample, no network):

```bash
cd api
uv run python scripts/verify_auto_turn.py                                 # a finished question
uv run python scripts/verify_auto_turn.py --text "So I was thinking that"  # an unfinished one
```

You should see the finished question end within a few hundred milliseconds of the
speech, and the unfinished one held for about `SMART_TURN_STOP_S`.

### Holding silence

In robot and hands-free sessions Kairos has a seventh move, `hold_silence`: when your turn ends it can
say nothing and keep listening, so you can finish the thought. Whatever you say next
joins what you already said and is answered once. If you say nothing for
`HOLD_SILENCE_MAX_S`, it answers what you said, and it will not hold again on that
silence. Each hold is a row on the tape with no response (`show_tape.py` prints
`— (held silence)`), and what followed is written against it as `silence_resumed`,
`silence_expired` or `silence_prompted` (you said "hello?").

`kairos.state` messages now carry `move`, the arm chosen for the reply, so the robot
can show it. The web page ignores it.

The eval for the hold-or-answer choice (needs `OPENROUTER_API_KEY` and
`BRAINTRUST_API_KEY`; see `api/evals/README.md`):

```bash
cd api && uv run braintrust eval evals/eval_hold_silence.py
```

### The robot app

The app itself lives in [`robot/`](robot/README.md): install steps, settings, what to
expect, and tuning. It installs on the robot, not the Mac (reachy-mini does not build
on macOS). To score the wake word on your own clips from the Mac:

```bash
cd robot
PYTHONPATH=. uv run --no-project --with numpy --with onnxruntime --with sherpa-onnx \
  --with sentencepiece --with pydantic-settings --with httpx \
  python scripts/verify_wake.py --positives clips/jarvis --negatives clips/other
```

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
[localhost:3000](http://localhost:3000), switch **Push to talk** on so each line is
sent exactly when you choose, press **Start talking**, then for each line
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

## Development

- Python: `cd api && uv run ruff check . && uv run ruff format .`
- Frontend: `cd src && bun run lint && bun run typecheck && bun run build`
- Frontend types come from the backend's Pydantic models — never hand-maintained:

```bash
cd api && uv run python scripts/export_schemas.py   # models -> src/lib/schemas/*.json
cd ../src && bun run generate:types                 # schemas -> lib/generated/*.d.ts
```
