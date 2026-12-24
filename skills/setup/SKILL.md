---
name: zoroval-setup
description: Set up Zoroval tracing in a Python, TypeScript/JavaScript or Go repo end to end. Detects the starting point (no tracing, Langfuse, OpenTelemetry only, OpenInference or OpenLLMetry, LangSmith, Vercel AI SDK, serverless or pre-fork servers, monorepos, env files and secrets managers), shows a plan and a diff, signs in with the device flow, proves the first trace arrived grouped as whole conversations, and leaves a rollback list. Use when the user asks to add Zoroval, send traces to Zoroval, or set up LLM monitoring with Zoroval.
---

# Set up Zoroval

Goal: the app's LLM calls show up in Zoroval as whole conversations (one trace per chat), and you prove it with `zoroval doctor`.

## Which SDK

Use the SDK for the language of the code that calls the model, not for the repo's other files. A Python app behind a Cloudflare Worker that only forwards requests is a Python service; leave the Worker alone.

| The model is called from | SDK | Commands |
|---|---|---|
| Python (OpenAI, Anthropic) | `pip install zoroval` | `zoroval detect\|login\|doctor\|logout` |
| TypeScript or JavaScript (OpenAI through `openai` or `fetch`, or Anthropic through `@anthropic-ai/sdk`) | `npm install zoroval` | `npx zoroval detect\|login\|doctor\|logout` |
| Go (`openai-go`, `anthropic-sdk-go`, `go-openai`, `google.golang.org/genai`, `net/http`) | `go get github.com/zoroval/zoroval-go` | `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest detect\|login\|doctor\|logout` (follow **Steps (Go)** in [get-started.md](https://zoroval.com/get-started.md)) |
| The Vercel AI SDK (`ai`), or TypeScript or JavaScript calling another provider (for example Gemini) | no SDK, OpenTelemetry (case 6) | `npx zoroval login\|doctor` |

The CLIs print the same report and take the same commands. Flags match except the env file option: Python uses `--env-file`, TypeScript uses `--file` (Node intercepts `--env-file`), and Go accepts both `--env-file` and `--file`. Below, `zoroval <command>` means the one for the service you are working on, so a TypeScript service runs `npx zoroval <command>` and a Go service runs `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest <command>` (following **Steps (Go)** in [get-started.md](https://zoroval.com/get-started.md)). Never ask a TypeScript or Go service to install Python, or a Python or Go service to install Node packages. For several services, or multiple languages, set up each service with its own SDK (case 8).

## Rules (never break these)

1. Never print or log an ingest key, paste it into chat, or put it in a tracked file. Never commit it.
2. When checking which env vars are set, read names only. `zoroval detect` already does this.
3. Show the diff before every edit and wait for the user's yes.
4. Get authorization before changing deploy files, CI, hosting settings, secrets managers or OTel Collector config. Follow section 9 to configure the key for an authorized deployment.
5. Do not commit. List every file you changed, so rollback is "restore these files and run `zoroval logout`".
6. Never copy another vendor's secret (Langfuse, LangSmith, Phoenix) into Zoroval config, and never send it anywhere.
7. When you cannot tell (two possible conversation ids, an unknown framework), stop and ask.
8. If the prompt gave a `ZOROVAL_SETUP` value, keep it set for every `zoroval` command you run.
9. Keep changes strictly limited to Zoroval instrumentation. Do not touch database migrations, unrelated files, or existing tests unless the developer asks. Show a short plan and minimal diff before editing.
10. Start with SDK defaults (redaction off; pass a stable user or anonymous visitor ID such as `user_id`, `account_id`, or `visitor_id` raw with `conversation()` when already clearly available in the handler). Do not pause setup to ask about optional redaction or user-ID hashing; mention in your final summary that optional built-in redaction and local user-ID hashing are available in the SDK README if needed.
11. Classify LLM call sites silently with zero extra setup questions and show the choices in the diff: (1) user-facing chats go in `conversation` + `turn`, (2) non-chat agents or jobs to monitor go in `trace`, and (3) internal background helpers (title generators, intent routers returning control JSON, topic or memory workers) are wrapped with `zoroval.ignore()` (Python), `zoroval.ignore()` (TypeScript), or `zoroval.Ignore(ctx)` / an untraced client (Go).

## Order

1. **Detect.** Run `pip install zoroval` (or the project's package manager) in the project's environment, then `zoroval detect --json` (for TypeScript: `npm install zoroval`, or the project's package manager, then `npx zoroval detect --json`). Read `cases`, `explain_only`, `llm_calls`, `chat_id_candidates`, `user_id_candidates`, `entry_points`, `env` and `notes`. If the app already has a local `ZOROVAL_INGEST_KEY`, skip the login step.
2. **Plan.** Tell the user, in a short list: which case(s) apply, which files you will change, what the conversation id will be, and which stable user or anonymous visitor id (if any) you will pass. Use the case sections below. Start from `plan` in the detect output.
3. **Ask.** Get a yes on the plan. Ask which variable is the conversation id when `notes` says there are several, or none.
4. **Edit.** For each file: show the diff, wait for yes, apply. Keep edits minimal. The app must load the env file at startup (Python: for example python-dotenv; TypeScript: `.env.local` is loaded by Next.js and `.dev.vars` by `wrangler dev`, other Node apps need `node --env-file-if-exists=.env` on Node 20.19 or 22.9 and newer, otherwise dotenv) so `ZOROVAL_INGEST_KEY` is set. Add that loading if the app does not have it, after asking, and make sure the app still starts when the file is absent: production gets the key from the host, and plain `--env-file` exits with an error when the file is missing.
5. **Log in.** Run `zoroval login`. With a `ZOROVAL_SETUP` value it connects on its own. Without one it prints a link and a code; ask the user to open it, sign in, check the code and approve. The command writes the key to the git-ignored env file with mode 600 and never shows it (TypeScript: `.dev.vars` for a Worker, `.env.local` for Next.js, `.env` otherwise). If it refuses because the env file is not git-ignored, show the `.gitignore` diff that adds it, wait for yes, then run it again.
6. **Prove.** Run `zoroval doctor` (`npx zoroval doctor` in TypeScript). Success: `key`, `gateway`, `test trace`, `test trace processed` and `grouping` pass, and for TypeScript on a Worker there is no "worker context" warning. Setup is complete once the test trace passes. Zoroval opens the project as Pending and switches it to Connected when the app sends its first real trace, when the developer runs or deploys it. Do not loop on `doctor --wait` or wait for app traffic. Optional, only if the app is already running locally and the user wants to try it now: send two messages in one chat and check the trace in Zoroval.
7. **Report.** Say what changed (file list), what was proven, and the rollback steps. Say what you did not do (for example: production key not set).

## Rollback (every case)

1. Restore the files you changed (`git checkout -- <files>`, or undo your edits if the user had uncommitted work in them; check `git status` first).
2. Run `zoroval logout` (`npx zoroval logout` in TypeScript). It removes the lines `zoroval login` wrote and deletes the env file if login created it.
3. If the key will not be used again, tell the user to revoke it on the project's Keys page (the logout output names its key id).

## Snippets

Entry point (after any existing tracing setup, before the first LLM call; client creation order does not matter):

```python
import zoroval

zoroval.init()  # reads ZOROVAL_INGEST_KEY; wraps OpenAI and Anthropic; never raises
```

One chat turn (chat apps). The conversation id is the app's own chat or session id, never a per-request id:

```python
with zoroval.conversation(session_id, user_id=user_id):
    with zoroval.turn(input=text) as turn:
        ...existing handler body...
        turn.set_output(answer)
```

TypeScript. `init()` once at app start, wrap the client, and wrap one chat turn. The conversation id is the app's own chat or session id:

```ts
import * as zoroval from "zoroval";
import OpenAI from "openai";

zoroval.init(); // reads ZOROVAL_INGEST_KEY; never throws
const openai = zoroval.wrapOpenAI(new OpenAI());

export async function handleMessage(chatId: string, userId: string, text: string) {
  return zoroval.conversation(chatId, { userId }, () =>
    zoroval.turn({ input: text }, async (turn) => {
      // ...existing handler body, using `openai`...
      turn.setOutput(answer);
      return answer;
    }));
}
```

For Anthropic clients in TypeScript, wrap with `const anthropic = zoroval.wrapAnthropic(new Anthropic())`. For plain `fetch` calls to OpenAI, use `const tracedFetch = zoroval.wrapFetch();` in place of `fetch`. For an OpenAI-compatible endpoint: `zoroval.wrapFetch(fetch, { baseURLs: ["https://llm.example.com/v1"] })`. Non-chat runs: `zoroval.trace("job-name", fn)`. Custom steps and tools: `zoroval.step(name, fn)` and `zoroval.tool(name, { arguments }, fn)`. Redaction is off by default (rule 10). Built-in: `zoroval.init({ redact: "basic" })`, the same rules as Python. Their own function: `zoroval.init({ redact: fn })`; both: `redact: ["basic", fn]`, built-in first. If `fn` throws or returns null, that field is dropped.

Non-chat runs in Python (agents, batch jobs): `with zoroval.trace("job-name"):`. Internal background helpers (title generators, intent routers returning control JSON, topic or memory workers):

```python
with zoroval.ignore():
    title = client.chat.completions.create(model="gpt-5-mini", messages=title_messages)

@zoroval.ignore
async def classify_intent(text: str):
    return await async_client.chat.completions.create(model="gpt-5-mini", messages=...)
```

`zoroval.ignore()` overrides an active `conversation()` or `turn()` and also honors OpenTelemetry's `suppress_instrumentation()`. Custom steps and tools: `@zoroval.step` and `@zoroval.tool` (sync or async). Redaction is off by default (rule 10). Built-in: `zoroval.init(redact="basic")` replaces card numbers, emails, phone numbers, Aadhaar, PAN and API keys or tokens with labels such as `[CARD]`. Their own function: `zoroval.init(redact=fn)`; both: `redact=["basic", fn]`, built-in first. If `fn` raises, that field is dropped, never sent raw. Redaction also applies to the standard prompt, output and document fields of other tools' spans (Langfuse, OpenInference, OTel GenAI), and GenAI log events are not sent while it is on.

## Cases

### 1. No tracing

Detect: `openai` or `anthropic` in dependencies, LLM calls in code, no tracing package.

Change (TypeScript): add `zoroval` to `package.json` (`npm install zoroval`); add `init()` at the app start and wrap the client with `wrapOpenAI` or `wrapAnthropic` (or use `wrapFetch` for OpenAI-compatible `fetch`); wrap user-facing chat handlers in `conversation(chatId, { userId }, ...)` and `turn()`, non-chat agents or jobs in `trace(name, fn)`, and internal background helpers (title generators, intent routers returning control JSON, topic or memory workers) in `zoroval.ignore()` or an untraced client; flush as in case 7. The chat id comes from the request, the session or the chat record (`chat_id_candidates`), and pass a stable user or anonymous visitor id as `userId` by default when clearly available (no extra setup questions; omit if absent).

Change (Python): add `zoroval` to the dependency file; add the entry-point snippet to the module that creates the LLM client or the app entry; wrap user-facing chat handlers in `conversation(<chat id>, user_id=<user id>)` and `turn()`, non-chat agents or jobs in `trace(name)`, and internal background helpers (title generators, intent routers returning control JSON, topic or memory workers) in `zoroval.ignore()` (with no extra setup questions). The chat id comes from the request, the session or the chat record (`chat_id_candidates`), and pass a stable user or anonymous visitor id as `user_id` by default when clearly available (`user_id_candidates`; no extra setup questions; omit if absent). If the conversation id is unclear, ask.

Rollback: restore the files, `zoroval logout`.

### 2. Already on Langfuse (SDK v3 or later, OpenTelemetry based)

Detect: `langfuse` with major version 3 or more (`tracing.langfuse.major`), `@observe` or `langfuse.openai`, `LANGFUSE_*` names.

Change: add `zoroval` to dependencies and the entry-point snippet right after `Langfuse()` is created (or after the first Langfuse import if it is created lazily). Zoroval attaches to Langfuse's provider. Do not add another OpenAI wrapper: when `langfuse.openai` is in use, Zoroval reads Langfuse's spans and makes none of its own (no duplicates, in either install order). Langfuse's `session_id` (through `propagate_attributes(session_id=...)`) is the conversation id; add `zoroval.conversation()` only if the app sets no session id. Langfuse keeps working; no Langfuse key is read or copied.

Rollback: remove the two lines and the dependency, `zoroval logout`.

### 2b. Langfuse SDK v2 (not OpenTelemetry) - explain only

Detect: `langfuse` below version 3.

Do not edit. Explain the three choices and let the user pick: (a) upgrade Langfuse to v3 or later, then follow case 2; (b) add Zoroval beside it, but both wrap OpenAI, so the user must keep only one wrapper (Zoroval's or `langfuse.openai`); (c) export from Langfuse and upload the JSON in the Zoroval app.

### 3. OpenTelemetry only (own TracerProvider or a Collector)

Detect: `opentelemetry-sdk`, `TracerProvider(` or `set_tracer_provider` in code, `OTEL_EXPORTER_OTLP_*` names, a Collector config.

Change (default): the entry-point snippet right after `trace.set_tracer_provider(provider)`. Zoroval adds its own processor to that provider, exports only GenAI spans (never the app's HTTP or database spans), and adds the OpenAI and Anthropic wrappers. Wrap chat handlers in `conversation()`. Tell the user: Zoroval's LLM spans also go to their existing exporter, with prompt content; if that backend must not hold some of it, use `redact` (see the Python line above; their exporter gets the redacted spans too) or a filter on their side.

Option (only with explicit consent, production config): a second OTLP exporter in the Collector pointing at `https://ingest.zoroval.com` with header `Authorization: Bearer ${env:ZOROVAL_INGEST_KEY}`. Show the YAML diff; do not apply it without a yes.

Rollback: remove the lines (or the exporter block), `zoroval logout`.

### 4. OpenInference or OpenLLMetry present (LangChain, LlamaIndex, others)

Detect: `openinference-instrumentation-*`, `traceloop-sdk`, or OpenLLMetry's `opentelemetry-instrumentation-<provider>` packages.

Change: the entry-point snippet after their instrumentor is set up. Keep their instrumentor. Zoroval does not wrap a client their instrumentor already covers, and reads their spans as they are. The conversation id: their session attribute (`using_session(id)` in OpenInference, `association_properties` in OpenLLMetry) or `zoroval.conversation(id)`; both work.

Rollback: remove the lines, `zoroval logout`.

### 5. LangSmith in use - explain only

Detect: `langsmith`, `@traceable`, `LANGSMITH_*` or `LANGCHAIN_TRACING*` names.

Do not edit unless the user asks. Explain: Zoroval runs beside LangSmith (case 1 changes, LangSmith untouched). For LangChain apps, add the OpenInference LangChain instrumentor so chain steps reach Zoroval.

### 6. Vercel AI SDK or another TypeScript provider

Detect: `package.json` with `ai` or `@vercel/otel`, or TypeScript or JavaScript code that calls a provider other than OpenAI or Anthropic. A TypeScript app that only calls OpenAI or Anthropic directly is case 1, even if it has `@opentelemetry/*` packages.

Change: send OTLP to Zoroval from `instrumentation.ts`, with the key read from the environment:

```ts
import { OTLPHttpJsonTraceExporter, registerOTel } from "@vercel/otel";

export function register() {
  registerOTel({
    serviceName: "<service>",
    traceExporter: new OTLPHttpJsonTraceExporter({
      url: `${process.env.ZOROVAL_INGEST_URL ?? "https://ingest.zoroval.com"}/v1/traces`,
      headers: { Authorization: `Bearer ${process.env.ZOROVAL_INGEST_KEY}` },
    }),
  });
}
```

Turn on AI SDK telemetry per call, with the chat id as metadata: `experimental_telemetry: { isEnabled: true, functionId: "chat", metadata: { sessionId: chatId } }`. Write the key with `npx zoroval login` (Next.js apps get `.env.local`, which Next.js loads). Prove with `npx zoroval doctor`; no Python is needed.

Rollback: restore the two files, `npx zoroval logout`.

### 7. Serverless or pre-fork servers

Detect: Lambda handlers (`handler(event, context)`), `serverless.yml`, SAM or Vercel Python functions; gunicorn or uvicorn with workers, `--preload`, Celery.

Change:
- Serverless: the entry-point snippet at module level (once per cold start) and `zoroval.flush()` at the end of every handler, in a `finally`, because the container can freeze or stop right after it returns:

  ```python
  def handler(event, context):
      try:
          ...existing body...
      finally:
          zoroval.flush()
  ```
- TypeScript on Node servers (Express, Fastify, long-running processes): nothing extra; spans are sent in the background and when the process exits. In a short script, `await zoroval.flush()` before it ends.
- TypeScript on Cloudflare Workers: wrap the export, `export default zoroval.withZoroval({ async fetch(request, env, ctx) { ... } })`. It reads `ZOROVAL_INGEST_KEY` from the Worker's bindings and sends the trace after the response. Add `nodejs_als` to `compatibility_flags` in `wrangler.toml` or `wrangler.jsonc` (a deploy file: diff and yes first), or turns are not grouped into conversations; `detect` notes it and `doctor` warns. A Worker that only forwards requests to a container or another service needs neither.
- TypeScript on Next.js: `after(() => zoroval.flush());` (from `next/server`) at the start of each route that calls the model. Other Vercel functions: `waitUntil(zoroval.flush())` from `@vercel/functions`.
- Pre-fork servers (gunicorn, uvicorn workers, Celery prefork): nothing extra. The SDK restarts its export thread in each worker after fork, also with `--preload`. Do not add a `post_fork` hook.

Rollback: restore the files, `zoroval logout`.

### 8. Monorepo or several services - choose services only

Detect: more than one `pyproject.toml`, `requirements.txt`, `package.json` or `go.mod`; compose or deploy files with several services.

Ask which services send traces. Then apply the matching case to each chosen service, one at a time, with the SDK of that service's language: `zoroval login --root <service folder>` (Python), `npx zoroval login --root <service folder>` (TypeScript) or `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest login --root <service folder>` (Go) per service (one key per service, all bound to the same project), and a distinct `service_name=` in each Python `init()` (`serviceName` in TypeScript, `zoroval.WithServiceName(name)` in Go). A repo with a Python service and a TypeScript service gets `pip install zoroval` in the first and `npm install zoroval` in the second; a Go service gets `go get github.com/zoroval/zoroval-go`.

### 9. Env files and secrets managers

Detect: `.env*` files (with tracked and ignored status), a dotenv loader, Dockerfile, `railway.json`, `vercel.json`, `fly.toml`, Kubernetes manifests, CI files, secrets-manager references.

Development: `zoroval login` writes the key to the git-ignored env file (it checks: inside the project, not a symlink, untracked, git-ignored; mode 600). In TypeScript the file is `.dev.vars` for a Worker, `.env.local` for Next.js and `.env` otherwise; pick another with `--file <path>`. If the app does not load that file, tell the user to run it with their dotenv loader (for example `dotenv run -- python app.py`, or `node --env-file-if-exists=.env` for Node) or export the variable; do not add a loader without asking. Never use plain `--env-file` in a start script, it stops the app where `.env` is missing.

Zoroval focuses on production traffic so Review surfaces real user failures rather than development noise. If you want to test staging separately, create a separate Zoroval project for staging.

Use these steps for an authorized production deployment to the same Zoroval project and ingest endpoint.

1. Use the host's configured `ZOROVAL_INGEST_KEY` if it is already set.
2. Otherwise, transfer only the `ZOROVAL_INGEST_KEY` verified by `doctor` from `.env`, `.env.local` or `.dev.vars` directly to the host's secret or environment variable interface. Use an input that keeps the value out of logs and tool output. For Cloudflare Workers, use `npx wrangler secret put ZOROVAL_INGEST_KEY`.

Mint a new key only if the user explicitly requests a separate production key or a different Zoroval project. Have the user run the appropriate command in their terminal and approve the login for the intended project in the browser.

- For Python, run `zoroval login --name "<service> production" --env-file .env.production --replace`.
- For TypeScript, run `npx zoroval login --name "<service> production" --file .env.production --replace`.
- For Go, run `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest login --name "<service> production" --env-file .env.production --replace`.

Use a git-ignored `.env.production`, transfer the new key through the host's secret interface, then delete the file. Revoke unused keys on the project's Keys page.

Never put the key in Dockerfiles, CI files or committed config.

## What success looks like

- `zoroval doctor` prints only `ok` and `warn` lines, and the test trace checks pass. The project shows Pending until the app's first real trace, then Connected.
- Optional, if the app is running locally: for chat apps, two messages in one chat give one trace with two turns. If the app is not a chat app, say so and use `zoroval.trace()` (Python), `zoroval.trace(name, fn)` (TypeScript) or `zoroval.StartTrace(ctx, name)` (Go).
- The user has the changed-file list and the rollback steps.
