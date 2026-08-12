# Engineering Rules

## Working Agreement

- If anything at all is unclear or ambiguous, ask a follow-up before proceeding. Never assume or spin wheels reasoning.
- Minimal diffs: change only what's asked. No drive-by refactors or renames.
- You can comment out code instead of removing it if it will likely be revisited. Put a comment above explaining why.
- ALWAYS try to just directly answeer the user's follow up question. For example, if the module isnt found, its probably because PYTHONPATH isnt set. You dont have to go searching context7 for simple questions where the user needs reminders of how things work. You can probably rely on your knowledge. Only search via MCP or grep through code if you truly dont know.

---

## Environment & Dependencies

- Use `uv` for package management in all Python projects and backends.
- Use `bun` for JS/TS package management.
- Before setting up, installing, or copying `.env.example`, check whether an existing `.env` or `.venv` is already present.
- Read from `.env` (if it exists) and pinpoint which variables still need to be filled in. Don't ask the user to list their variables.
- When you add an env var, update `.env.example` in the same change.
- User uses bash terminals, NOT zsh. So look at, refer to, or edit .bashrc instead of .zshrc

---

## Configuration

- Decouple configuration from source code using environment variables.
- Validate config with type-safe dataclasses or Pydantic.
- Nothing operationally tunable is hardcoded.

---

## Python — Structure & Style

- **Classes vs. functions:** use classes for state-focused code (managing data that changes over time), plain functions for action-focused code (transforming inputs into outputs without preserving state).
- Think ahead when designing classes — e.g. what happens when the database gets swapped out.
- Follow DRY and SOLID. Follow best practices for Pydantic data structures.
- Use generator expressions wherever possible.
- Format and lint with `ruff`.

### Docstrings

- Google style (indentation-based blocks) on every function and class method: `Args`, `Returns`, `Raises`.
- The `Raises` section names the probable/possible specific errors, even when the actual handling is generic.

### Comments

- Maximum 2 lines.
- Write them only when the code itself doesn't convey *why* a decision was made — that's what comments have always been for.
- It's fine to add these when first writing the code.

---

## Errors & Logging

- Define a small custom exception hierarchy per module, even in prototypes. Generic `try`/`except` is fine; generic exception *types* aren't.
- Use `logger.exception()` inside except blocks — it captures the traceback. Never `print`.
- Log the error before the final line of the except block.
- Log formatter must include `%(filename)s` (file name) or `%(pathname)s` (full path) so logs trace back to the module they came from.

---

## Async

- Never block the event loop — no sync HTTP, file, or DB calls in an async path.
- Batch where appropriate and when possible. Use semaphores thoughtfully. Second order think about potential bottlenecks given the reality of the async jobs/workloads.

---

## LLM & Agent Development

- Model names, temperatures, and token limits live in config, never hardcoded.
- Prompts live in versioned files, not inline strings.
- Always use Pydantic structured output parsing when the LLM is producing anything other than a plain message. Check context7 for how to do this in the specific library.
- Log tokens and latency per call.
- Deterministic settings (temp 0, fixed seed where available) for anything used in evals.
- Evals should be made from the ground up, starting with a small set of human-labeled examples. Use Braintrust for the eval platform/framework. Every "function" we use LLMs for (inputs -> outputs, or prompts) should have evals. Evals get their own dedicated folder in the project, alongside tests.

---

## Data Layer

- Data access sits behind a repository interface.
- Migrations via Alembic.
- Do not be superfluous when creating fields in new schema tables. Only use jsonb data type if its actually appropriate. Consider whether NoSQL or S3 is better, considering we're developing AI-centered applications, and those work with unstructured data.
- Never string-interpolated SQL.

---

## TypeScript & Frontend

- TypeScript `strict: true`. No `any`.
- Generate TS types from Pydantic-derived JSON Schema rather than hand-maintaining both sides.
- Use shadcn/ui for frontend design unless otherwise specified.

---

## Testing & Verification

- Do not write unit tests unless specifically asked. Linting, formatting, and compile checks are fine.
- If testing involves anything remotely long-running (data processing, running LLMs), finish your work and then give the user instructions on how to run it — don't run it for them.
- After doing new changes (e.g. a plan DAG step or implementing a plan), tell the user what commands to run himself for the net-new code, how/where to check the output, and what the user should see. Also add to a section in the main README for any new uv commands you mention here.

---

## Research/docs

- If you don't already have context on how to implement something in a library or SDK, look it up via the context7 MCP rather than guessing.
- If you find a paramter, field, feature, etc., in the library code or the docs, and you aren't 100% on what to set for that field, do deeper research on it and select a reasonable value, perhaps with a comment above it explaining why.

-- 

## Committing your work

- For now, since its just 1 dev, push everything to the main branch. Do NOT make a new branch or PR.
- As you code, carefully contemplate whether what you just did can be put into an atomic git commit. Commit your work atomically. If you have to revert or fix things, that can be another commit.# Engineering Rules

## Working Agreement

- If anything at all is unclear or ambiguous, ask a follow-up before proceeding. Never assume or spin wheels reasoning.
- Minimal diffs: change only what's asked. No drive-by refactors or renames.
- You can comment out code instead of removing it if it will likely be revisited. Put a comment above explaining why.
- ALWAYS try to just directly answeer the user's follow up question. For example, if the module isnt found, its probably because PYTHONPATH isnt set. You dont have to go searching context7 for simple questions where the user needs reminders of how things work. You can probably rely on your knowledge. Only search via MCP or grep through code if you truly dont know.

---

## Environment & Dependencies

- Use `uv` for package management in all Python projects and backends.
- Use `bun` for JS/TS package management.
- Before setting up, installing, or copying `.env.example`, check whether an existing `.env` or `.venv` is already present.
- Read from `.env` (if it exists) and pinpoint which variables still need to be filled in. Don't ask the user to list their variables.
- When you add an env var, update `.env.example` in the same change.
- User uses bash terminals, NOT zsh. So look at, refer to, or edit .bashrc instead of .zshrc
- Python imports in `api/` are scoped with direnv (`api/.envrc` exports `PYTHONPATH="$PWD"`). If `ModuleNotFoundError: No module named 'kairos'` shows up, `cd api` (with direnv hooked in `~/.bashrc`) — don't reach for `chflags` on `.pth` files or a global `PYTHONPATH` export.

---

## Configuration

- Decouple configuration from source code using environment variables.
- Validate config with type-safe dataclasses or Pydantic.
- Nothing operationally tunable is hardcoded.

---

## Python — Structure & Style

- **Classes vs. functions:** use classes for state-focused code (managing data that changes over time), plain functions for action-focused code (transforming inputs into outputs without preserving state).
- Think ahead when designing classes — e.g. what happens when the database gets swapped out.
- Follow DRY and SOLID. Follow best practices for Pydantic data structures.
- Use generator expressions wherever possible.
- Format and lint with `ruff`.

### Docstrings

- Google style (indentation-based blocks) on every function and class method: `Args`, `Returns`, `Raises`.
- The `Raises` section names the probable/possible specific errors, even when the actual handling is generic.

### Comments

- Maximum 2 lines.
- Write them only when the code itself doesn't convey *why* a decision was made — that's what comments have always been for.
- It's fine to add these when first writing the code.

---

## Errors & Logging

- Define a small custom exception hierarchy per module, even in prototypes. Generic `try`/`except` is fine; generic exception *types* aren't.
- Use `logger.exception()` inside except blocks — it captures the traceback. Never `print`.
- Log the error before the final line of the except block.
- Log formatter must include `%(filename)s` (file name) or `%(pathname)s` (full path) so logs trace back to the module they came from.

---

## Async

- Never block the event loop — no sync HTTP, file, or DB calls in an async path.
- Batch where appropriate and when possible. Use semaphores thoughtfully. Second order think about potential bottlenecks given the reality of the async jobs/workloads.

---

## LLM & Agent Development

- Model names, temperatures, and token limits live in config, never hardcoded.
- Prompts live in versioned files, not inline strings.
- Always use Pydantic structured output parsing when the LLM is producing anything other than a plain message. Check context7 for how to do this in the specific library.
- Log tokens and latency per call.
- Deterministic settings (temp 0, fixed seed where available) for anything used in evals.
- Evals should be made from the ground up, starting with a small set of human-labeled examples. Use Braintrust for the eval platform/framework. Every "function" we use LLMs for (inputs -> outputs, or prompts) should have evals. Evals get their own dedicated folder in the project, alongside tests.

---

## Data Layer

- Data access sits behind a repository interface.
- Migrations via Alembic.
- Do not be superfluous when creating fields in new schema tables. Only use jsonb data type if its actually appropriate. Consider whether NoSQL or S3 is better, considering we're developing AI-centered applications, and those work with unstructured data.
- Never string-interpolated SQL.

---

## TypeScript & Frontend

- TypeScript `strict: true`. No `any`.
- Generate TS types from Pydantic-derived JSON Schema rather than hand-maintaining both sides.
- Use shadcn/ui for frontend design unless otherwise specified.

---

## Testing & Verification

- Do not write unit tests unless specifically asked. Linting, formatting, and compile checks are fine.
- If testing involves anything remotely long-running (data processing, running LLMs), finish your work and then give the user instructions on how to run it — don't run it for them.
- After doing new changes (e.g. a plan DAG step or implementing a plan), tell the user what commands to run himself for the net-new code, how/where to check the output, and what the user should see. Also add to a section in the main README for any new uv commands you mention here.

---

## Research/docs

- If you don't already have context on how to implement something in a library or SDK, look it up via the context7 MCP rather than guessing.
- If you find a paramter, field, feature, etc., in the library code or the docs, and you aren't 100% on what to set for that field, do deeper research on it and select a reasonable value, perhaps with a comment above it explaining why.

-- 

## Committing your work

- For now, since its just 1 dev, push everything to the main branch. Do NOT make a new branch or PR.
- As you code, carefully contemplate whether what you just did can be put into an atomic git commit. Commit your work atomically. If you have to revert or fix things, that can be another commit.# Engineering Rules

## Working Agreement

- If anything at all is unclear or ambiguous, ask a follow-up before proceeding. Never assume or spin wheels reasoning.
- Minimal diffs: change only what's asked. No drive-by refactors or renames.
- You can comment out code instead of removing it if it will likely be revisited. Put a comment above explaining why.
- ALWAYS try to just directly answeer the user's follow up question. For example, if the module isnt found, its probably because PYTHONPATH isnt set. You dont have to go searching context7 for simple questions where the user needs reminders of how things work. You can probably rely on your knowledge. Only search via MCP or grep through code if you truly dont know.

---

## Environment & Dependencies

- Use `uv` for package management in all Python projects and backends.
- Use `bun` for JS/TS package management.
- Before setting up, installing, or copying `.env.example`, check whether an existing `.env` or `.venv` is already present.
- Read from `.env` (if it exists) and pinpoint which variables still need to be filled in. Don't ask the user to list their variables.
- When you add an env var, update `.env.example` in the same change.
- User uses bash terminals, NOT zsh. So look at, refer to, or edit .bashrc instead of .zshrc

---

## Configuration

- Decouple configuration from source code using environment variables.
- Validate config with type-safe dataclasses or Pydantic.
- Nothing operationally tunable is hardcoded.

---

## Python — Structure & Style

- **Classes vs. functions:** use classes for state-focused code (managing data that changes over time), plain functions for action-focused code (transforming inputs into outputs without preserving state).
- Think ahead when designing classes — e.g. what happens when the database gets swapped out.
- Follow DRY and SOLID. Follow best practices for Pydantic data structures.
- Use generator expressions wherever possible.
- Format and lint with `ruff`.

### Docstrings

- Google style (indentation-based blocks) on every function and class method: `Args`, `Returns`, `Raises`.
- The `Raises` section names the probable/possible specific errors, even when the actual handling is generic.

### Comments

- Maximum 2 lines.
- Write them only when the code itself doesn't convey *why* a decision was made — that's what comments have always been for.
- It's fine to add these when first writing the code.

---

## Errors & Logging

- Define a small custom exception hierarchy per module, even in prototypes. Generic `try`/`except` is fine; generic exception *types* aren't.
- Use `logger.exception()` inside except blocks — it captures the traceback. Never `print`.
- Log the error before the final line of the except block.
- Log formatter must include `%(filename)s` (file name) or `%(pathname)s` (full path) so logs trace back to the module they came from.

---

## Async

- Never block the event loop — no sync HTTP, file, or DB calls in an async path.
- Batch where appropriate and when possible. Use semaphores thoughtfully. Second order think about potential bottlenecks given the reality of the async jobs/workloads.

---

## LLM & Agent Development

- Model names, temperatures, and token limits live in config, never hardcoded.
- Prompts live in versioned files, not inline strings.
- Always use Pydantic structured output parsing when the LLM is producing anything other than a plain message. Check context7 for how to do this in the specific library.
- Log tokens and latency per call.
- Deterministic settings (temp 0, fixed seed where available) for anything used in evals.
- Evals should be made from the ground up, starting with a small set of human-labeled examples. Use Braintrust for the eval platform/framework. Every "function" we use LLMs for (inputs -> outputs, or prompts) should have evals. Evals get their own dedicated folder in the project, alongside tests.

---

## Data Layer

- Data access sits behind a repository interface.
- Migrations via Alembic.
- Do not be superfluous when creating fields in new schema tables. Only use jsonb data type if its actually appropriate. Consider whether NoSQL or S3 is better, considering we're developing AI-centered applications, and those work with unstructured data.
- Never string-interpolated SQL.

---

## TypeScript & Frontend

- TypeScript `strict: true`. No `any`.
- Generate TS types from Pydantic-derived JSON Schema rather than hand-maintaining both sides.
- Use shadcn/ui for frontend design unless otherwise specified.

---

## Testing & Verification

- Do not write unit tests unless specifically asked. Linting, formatting, and compile checks are fine.
- If testing involves anything remotely long-running (data processing, running LLMs), finish your work and then give the user instructions on how to run it — don't run it for them.
- After doing new changes (e.g. a plan DAG step or implementing a plan), tell the user what commands to run himself for the net-new code, how/where to check the output, and what the user should see. Also add to a section in the main README for any new uv commands you mention here.

---

## Research/docs

- If you don't already have context on how to implement something in a library or SDK, look it up via the context7 MCP rather than guessing.
- If you find a paramter, field, feature, etc., in the library code or the docs, and you aren't 100% on what to set for that field, do deeper research on it and select a reasonable value, perhaps with a comment above it explaining why.

-- 

## Committing your work

- For now, since its just 1 dev, push everything to the main branch. Do NOT make a new branch or PR.
- As you code, carefully contemplate whether what you just did can be put into an atomic git commit. Commit your work atomically. If you have to revert or fix things, that can be another commit.# Engineering Rules

## Working Agreement

- If anything at all is unclear or ambiguous, ask a follow-up before proceeding. Never assume or spin wheels reasoning.
- Minimal diffs: change only what's asked. No drive-by refactors or renames.
- You can comment out code instead of removing it if it will likely be revisited. Put a comment above explaining why.
- ALWAYS try to just directly answeer the user's follow up question. For example, if the module isnt found, its probably because PYTHONPATH isnt set. You dont have to go searching context7 for simple questions where the user needs reminders of how things work. You can probably rely on your knowledge. Only search via MCP or grep through code if you truly dont know.

---

## Environment & Dependencies

- Use `uv` for package management in all Python projects and backends.
- Use `bun` for JS/TS package management.
- Before setting up, installing, or copying `.env.example`, check whether an existing `.env` or `.venv` is already present.
- Read from `.env` (if it exists) and pinpoint which variables still need to be filled in. Don't ask the user to list their variables.
- When you add an env var, update `.env.example` in the same change.
- User uses bash terminals, NOT zsh. So look at, refer to, or edit .bashrc instead of .zshrc
- Python imports in `api/` are scoped with direnv (`api/.envrc` exports `PYTHONPATH="$PWD"`). If `ModuleNotFoundError: No module named 'kairos'` shows up, `cd api` (with direnv hooked in `~/.bashrc`) — don't reach for `chflags` on `.pth` files or a global `PYTHONPATH` export.

---

## Configuration

- Decouple configuration from source code using environment variables.
- Validate config with type-safe dataclasses or Pydantic.
- Nothing operationally tunable is hardcoded.

---

## Python — Structure & Style

- **Classes vs. functions:** use classes for state-focused code (managing data that changes over time), plain functions for action-focused code (transforming inputs into outputs without preserving state).
- Think ahead when designing classes — e.g. what happens when the database gets swapped out.
- Follow DRY and SOLID. Follow best practices for Pydantic data structures.
- Use generator expressions wherever possible.
- Format and lint with `ruff`.

### Docstrings

- Google style (indentation-based blocks) on every function and class method: `Args`, `Returns`, `Raises`.
- The `Raises` section names the probable/possible specific errors, even when the actual handling is generic.

### Comments

- Maximum 2 lines.
- Write them only when the code itself doesn't convey *why* a decision was made — that's what comments have always been for.
- It's fine to add these when first writing the code.

---

## Errors & Logging

- Define a small custom exception hierarchy per module, even in prototypes. Generic `try`/`except` is fine; generic exception *types* aren't.
- Use `logger.exception()` inside except blocks — it captures the traceback. Never `print`.
- Log the error before the final line of the except block.
- Log formatter must include `%(filename)s` (file name) or `%(pathname)s` (full path) so logs trace back to the module they came from.

---

## Async

- Never block the event loop — no sync HTTP, file, or DB calls in an async path.
- Batch where appropriate and when possible. Use semaphores thoughtfully. Second order think about potential bottlenecks given the reality of the async jobs/workloads.

---

## LLM & Agent Development

- Model names, temperatures, and token limits live in config, never hardcoded.
- Prompts live in versioned files, not inline strings.
- Always use Pydantic structured output parsing when the LLM is producing anything other than a plain message. Check context7 for how to do this in the specific library.
- Log tokens and latency per call.
- Deterministic settings (temp 0, fixed seed where available) for anything used in evals.
- Evals should be made from the ground up, starting with a small set of human-labeled examples. Use Braintrust for the eval platform/framework. Every "function" we use LLMs for (inputs -> outputs, or prompts) should have evals. Evals get their own dedicated folder in the project, alongside tests.

---

## Data Layer

- Data access sits behind a repository interface.
- Migrations via Alembic.
- Do not be superfluous when creating fields in new schema tables. Only use jsonb data type if its actually appropriate. Consider whether NoSQL or S3 is better, considering we're developing AI-centered applications, and those work with unstructured data.
- Never string-interpolated SQL.

---

## TypeScript & Frontend

- TypeScript `strict: true`. No `any`.
- Generate TS types from Pydantic-derived JSON Schema rather than hand-maintaining both sides.
- Use shadcn/ui for frontend design unless otherwise specified.

---

## Testing & Verification

- Do not write unit tests unless specifically asked. Linting, formatting, and compile checks are fine.
- If testing involves anything remotely long-running (data processing, running LLMs), finish your work and then give the user instructions on how to run it — don't run it for them.
- After doing new changes (e.g. a plan DAG step or implementing a plan), tell the user what commands to run himself for the net-new code, how/where to check the output, and what the user should see. Also add to a section in the main README for any new uv commands you mention here.

---

## Research/docs

- If you don't already have context on how to implement something in a library or SDK, look it up via the context7 MCP rather than guessing.
- If you find a paramter, field, feature, etc., in the library code or the docs, and you aren't 100% on what to set for that field, do deeper research on it and select a reasonable value, perhaps with a comment above it explaining why.

-- 

## Committing your work

- For now, since its just 1 dev, push everything to the main branch. Do NOT make a new branch or PR.
- As you code, carefully contemplate whether what you just did can be put into an atomic git commit. Commit your work atomically. If you have to revert or fix things, that can be another commit.