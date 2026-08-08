---
name: find-cross-session-memory
description: Find and retrieve cross-session memory for Cloud Agents — prior agent runs, repo memory files, and durable project context. Use when the user asks about long-term memory, past sessions, what was decided before, or when you need context from earlier work.
environments: [cloud]
---
# Find Cross-Session Memory

Use this skill when the user asks about long-term or cross-session memory, wants to resume prior work, or you need context that may live outside the current conversation. Cloud Agents start each run without prior chat history unless you retrieve it.

## When to invoke

- User asks whether you can see or access cross-session / long-term memory
- User references a prior agent run, earlier decision, or "what we discussed last time"
- Task depends on architecture decisions, memory design, or unfinished work from another session
- You would otherwise guess about historical context

Do **not** invoke for in-repo facts you can answer from the current checkout alone (README, code, committed docs).

## Memory sources (check in order)

| Source | Where | Best for |
| --- | --- | --- |
| **Prior Cloud Agent runs** | `cursor-cloud` MCP | Decisions, designs, and debugging from earlier cloud agents on this repo |
| **Repo memory files** | Workspace | Durable notes the team committed (`MEMORY.md`, `docs/memory.md`, `docs/session.md`, etc.) |
| **Rules and AGENTS.md** | Workspace | Standing instructions and engineering conventions |
| **Application memory layer** | `api/kairos/memory/` etc. | Product memory subsystem — not Cursor agent memory |

## Workflow: prior Cloud Agent runs

Use the built-in **Cursor Cloud MCP** (`cursor-cloud`). Tool names may be prefixed (e.g. `cursor-cloud-list-cloud-agents`).

### 1. Orient

Call `run-info` to get the current run's `bcId`, repo, and URL.

### 2. Browse related runs

Call `list-cloud-agents` with filters when helpful:

- Same repository (default when no saved environment is linked)
- `sources`, `statuses`, `createdAfter` / `createdBefore` to narrow
- Page with `offset` / `nextOffset` when `hasMore` is true

Prefer runs whose **name** matches the topic (e.g. "memory", "Cognee", "architecture"). Skip the current run unless the user asks about it.

### 3. Fetch details

For selected `bcId`s, call `batch-fetch-details`:

- Set `includeTranscripts: true` when you need conversation content
- Set `includeDiffMetadata: true` when code-change context matters
- Set `includeEvents: true` for setup/PR failures

Transcripts are written under `/tmp/cursor/cloud-agent-transcripts/<datetime-id>/<bcId>/transcript.json` and can be **very large**.

### 4. Read transcripts safely

**Never read full `transcript.json` files directly into your main context.**

Instead:

1. Use a **subagent** (`Task` tool) to search and summarize a transcript for the specific question
2. Or use shell search (`rg`, `jq`) on the transcript file for keywords, then read only matching sections
3. Synthesize findings for the user with links to the source run URL

### 5. Report

Lead with what you found (or that nothing relevant exists). Include:

- Which runs you checked (name + URL)
- A concise summary of relevant decisions or open questions
- Gaps — e.g. desktop-only chats not visible via Cloud MCP

## Workflow: repo memory files

Search the workspace for committed context files:

```bash
# Common locations (adapt to repo conventions)
ls -la MEMORY.md docs/session.md docs/memory.md docs/AGENT.md 2>/dev/null
rg -l -i 'resume here|cross.session|long.term memory' docs/ .cursor/ 2>/dev/null | head -20
```

Read hits in priority order: `docs/session.md` (look for `## RESUME HERE`) → `docs/memory.md` / `MEMORY.md` → `AGENTS.md` → relevant ADRs or plan docs (`MVP-PLAN.md`, etc.).

## Workflow: product memory subsystem

If the question is about **Kairos user memory** (facts, traits, narratives), inspect `api/kairos/memory/` and related docs — that is application data, not agent session history.

## Access limits

- Cloud MCP lists runs **you** can access (your runs; team admins may see more)
- Non-admin users cannot read other team members' transcripts
- Desktop/local Cursor transcripts (`~/.cursor/projects/*/agent-transcripts/`) are **not** on the cloud VM unless copied into the repo
- There is no automatic injection of prior sessions — you must fetch explicitly

## Response

- Answer the user's question directly first
- Cite source runs (URL) or repo files when summarizing prior work
- If memory is empty, say so clearly and offer to create durable notes in the repo if the user wants continuity
