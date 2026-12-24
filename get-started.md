# Set up Zoroval (for coding agents)

You are helping a developer send their LLM app's traces to Zoroval. Follow these steps. Canonical copy: https://zoroval.com/get-started.md. The full procedure, with one section per starting point, is the setup skill: https://github.com/Zoroval/zoroval-python/blob/main/skills/setup/SKILL.md.

## Rules

- Never print or log the ingest key, paste it into chat, or put it in a tracked file. Never commit it.
- When checking which env vars are set, read names only.
- Show a diff before every edit and wait for the developer's yes.
- Get authorization before changing deploy files, CI, hosting settings, secrets managers or Collector config.
- Do not commit. Keep a list of changed files for rollback.
- If the prompt gave a `ZOROVAL_SETUP` value, keep it set for every `zoroval` command you run (`npx zoroval` and `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest` too).
- Keep changes strictly limited to Zoroval instrumentation. Do not touch database migrations, unrelated files, or existing tests unless the developer asks. Show a short plan and minimal diff before editing.
- Start with SDK defaults (redaction off; pass a stable user or anonymous visitor ID such as `user_id`, `account_id`, or `visitor_id` raw with `conversation()` when already clearly available in the handler). Do not pause setup to ask about optional redaction or user-ID hashing; mention in your final summary that optional built-in redaction and local user-ID hashing are available in the SDK README if needed.
- Classify LLM call sites silently with zero extra setup questions and show the choices in the diff: (1) user-facing chats use `conversation` + `turn`, (2) non-chat agents or jobs to monitor use `trace`, and (3) internal background helpers (title generators, intent routers returning control JSON, topic or memory workers) are wrapped with `zoroval.ignore()` (Python), `zoroval.ignore()` (TypeScript), or `zoroval.Ignore(ctx)` / an untraced client (Go).

## Which SDK

Use the SDK for the language of the code that calls the model. Do not choose by the other files in the repo: a Python app behind a Cloudflare Worker that only forwards requests is a Python service.

- Python code calls OpenAI or Anthropic: follow **Steps (Python)**.
- TypeScript or JavaScript code calls OpenAI (the `openai` package or `fetch`) or Anthropic (`@anthropic-ai/sdk`): follow **Steps (TypeScript)**.
- Go code calls OpenAI (`openai-go` or `go-openai`), Anthropic (`anthropic-sdk-go`), Gemini (`google.golang.org/genai`) or compatible `net/http` endpoints: follow **Steps (Go)**. Module: `github.com/zoroval/zoroval-go` (repo: https://github.com/Zoroval/zoroval-go).
- The Vercel AI SDK (`ai`), or TypeScript or JavaScript code calling another provider (for example Gemini): use case 6 of the setup skill, the OpenTelemetry route. It needs no SDK.
- Apps that route across multiple supported providers in one repo, or call OpenAI-compatible endpoints (such as MiniMax, GLM, DeepSeek, or OpenRouter), are supported: attach Zoroval once to each model client or HTTP transport (`zoroval.Transport(base)` in Go for OpenAI, Anthropic, Gemini, or compatible `net/http`; `zoroval.wrapOpenAI`, `zoroval.wrapAnthropic`, or `zoroval.wrapFetch(fetch, { baseURLs: [...] })` for OpenAI-compatible `fetch` in TypeScript; or standard OpenAI/Anthropic client `base_url` in Python).
- Multiple languages: set up each service with its own SDK, one after the other. Do not install Python for a TypeScript or Go service, or Node packages for a Python or Go one.

## Steps (Python)

1. Install the package in the project's environment: `pip install zoroval` (or `uv add zoroval`, `poetry add zoroval`).
2. Run `zoroval detect --json`. It reports the starting point (`cases`), LLM calls, possible conversation ids and env file names. It never prints values.
3. Show the developer a short plan from the detect output and the skill. Ask which variable is the chat or conversation id if it is unclear.
4. Make the edits, each after a diff and a yes:
   - `import zoroval` and `zoroval.init()` at the app entry, after any existing tracing setup and after the env file is loaded. If the app does not already load `.env` (for example with python-dotenv), add that so `ZOROVAL_INGEST_KEY` is set at startup.
   - For chat apps: `with zoroval.conversation(chat_id, user_id=user_id):` around each chat turn (omit `user_id` if no stable user or anonymous visitor ID exists), so one chat becomes one trace.
   - For non-chat agents or jobs you want to monitor: `with zoroval.trace("job-name"):`.
   - For internal background helpers (title generators, intent routers returning control JSON, topic or memory workers): wrap with `with zoroval.ignore():` (or `async with zoroval.ignore():` or `@zoroval.ignore`).
   - For serverless handlers: `zoroval.flush()` in a `finally` at the end of each handler.
5. If no local key is configured, run `zoroval login`. With a `ZOROVAL_SETUP` value it connects on its own. Without one, ask the developer to open the printed link, sign in, check the code and approve. The key goes into the git-ignored `.env` with mode 600. If `.env` is not git-ignored, the command refuses: show the `.gitignore` diff, get a yes, run it again.
6. Run `zoroval doctor` and confirm the connection checks pass: `key`, `gateway`, `test trace`, `test trace processed` and `grouping`. Setup is complete once the test trace passes. Zoroval opens the project as Pending and switches it to Connected when the app sends its first real trace, which happens when the developer runs or deploys the app. Do not wait for app traffic. Optional, only if the app is already running locally and the developer wants to try it now: send two messages in one chat and check the trace in Zoroval.
7. Report the changed files, what doctor proved, and the rollback: restore the files and run `zoroval logout`.

## Steps (TypeScript)

1. Install the package with the project's package manager: `npm install zoroval` (or `pnpm add zoroval`, `yarn add zoroval`, `bun add zoroval`).
2. Run `npx zoroval detect --json`. It reports the starting point (`cases`), LLM calls, possible conversation ids, env file names and a `plan`. It never prints values.
3. Show the developer a short plan from the detect output and the skill. Ask which variable is the chat or conversation id if it is unclear.
4. Make the edits, each after a diff and a yes:
   - `import * as zoroval from "zoroval"` and `zoroval.init()` once at app start, before the first model call. Next.js loads `.env.local` itself. For other Node apps, add loading of `.env` at startup that does not fail when the file is missing, because production gets the key from the host: `node --env-file-if-exists=.env` on Node 20.19 or 22.9 and newer, otherwise dotenv (`import "dotenv/config"`). Plain `--env-file` makes the app exit when `.env` is absent. Ask before changing a start script.
   - Wrap the client: `const openai = zoroval.wrapOpenAI(new OpenAI())`. For plain `fetch` calls to OpenAI, use `zoroval.wrapFetch()` as the `fetch`; if the app calls OpenAI through its own base URL, pass `zoroval.wrapFetch(fetch, { baseURLs: [thatBase] })`.
   - For chat apps: `zoroval.conversation(chatId, { userId }, () => zoroval.turn({ input }, async (turn) => { ...; turn.setOutput(answer); }))` around each chat turn (omit `userId` if no stable user or anonymous visitor ID exists), so one chat becomes one trace. For non-chat agents or jobs to monitor, use `zoroval.trace("job-name", fn)`. For internal background helpers (title generators, intent routers returning control JSON, topic or memory workers), wrap with `zoroval.ignore()` or use an untraced client.
   - Send spans before the runtime stops. Long-running Node servers need nothing. Cloudflare Workers: `export default zoroval.withZoroval({ fetch })` (no `init()` needed), and add `nodejs_als` to `compatibility_flags` in `wrangler.toml` or `wrangler.jsonc`, or turns are not grouped into chats (this is a deploy file: show the diff first). Next.js routes: `after(() => zoroval.flush())`. Other Vercel functions: `waitUntil(zoroval.flush())` from `@vercel/functions`.
5. If no local key is configured, run `npx zoroval login`. With a `ZOROVAL_SETUP` value it connects on its own. Without one, ask the developer to open the printed link, sign in, check the code and approve. The key goes into a git-ignored file with mode 600: `.dev.vars` for a Worker, `.env.local` for Next.js, `.env` otherwise. If that file is not git-ignored, the command refuses: show the `.gitignore` diff, get a yes, run it again.
6. Run `npx zoroval doctor` and confirm the connection checks pass: `key`, `gateway`, `test trace`, `test trace processed` and `grouping`, and for Cloudflare Workers no `worker context` warning. Setup is complete once the test trace passes. Zoroval opens the project as Pending and switches it to Connected when the app sends its first real trace, which happens when the developer runs or deploys the app. Do not wait for app traffic. Optional, only if the app is already running locally (`wrangler dev`, `next dev` or your start command) and the developer wants to try it now: send two messages in one chat and check the trace in Zoroval.
7. Report the changed files, what doctor proved, and the rollback: restore the files and run `npx zoroval logout`.

## Steps (Go)

Use `github.com/zoroval/zoroval-go` (Go 1.22+, standard library only; repo: https://github.com/Zoroval/zoroval-go).

1. Install the module in the service's `go.mod`: `go get github.com/zoroval/zoroval-go`.
2. Run `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest detect --json`. It reports `cases`, `llm_calls`, `clients`, `chat_id_candidates`, `entry_points`, `env`, `warnings` and `plan`. It never prints values.
3. Show the developer a short plan from the detect output. Ask which variable is the chat or conversation id if it is unclear.
4. Make the edits, each after a diff and a yes:
   - Call `zoroval.Init()` once at startup, after the env file is loaded and before the first model call. Go does not read `.env` by itself: if the app has no other loader, add one that ignores a missing file (for example `_ = godotenv.Load()` from `github.com/joho/godotenv`) so `ZOROVAL_INGEST_KEY` is set locally; production gets the key from the host.
   - Connect the model client:
     - `openai-go` or `anthropic-sdk-go`: pass `option.WithMiddleware(zoroval.Middleware())` to `NewClient`.
     - `go-openai`: set `cfg.HTTPClient = &http.Client{Transport: zoroval.Transport(nil)}` on `openai.DefaultConfig` and make the client with `openai.NewClientWithConfig(cfg)`.
     - `google.golang.org/genai` (Gemini API): set `HTTPClient: &http.Client{Transport: zoroval.Transport(nil)}` in `genai.ClientConfig`. On Vertex AI, also call `config.UseDefaultCredentials()` before `genai.NewClient(ctx, config)`, because a custom `HTTPClient` disables automatic ADC lookup.
     - Plain `net/http` calls: use `&http.Client{Transport: zoroval.Transport(nil)}`, or wrap an existing transport with `zoroval.Transport(base)`.
   - For chat apps: attach the conversation and turn to `ctx`, pass that `ctx` to the model call, and end the turn: `ctx = zoroval.Conversation(ctx, chatID, zoroval.User(userID))` (omit `zoroval.User(userID)` if no stable user or anonymous visitor ID exists), `ctx, turn := zoroval.StartTurn(ctx, text)`, `defer turn.End()`, then `turn.SetOutput(answer)` (or `turn.SetError(err)` on failure). For non-chat runs to monitor, use `zoroval.StartTrace(ctx, name)`, `zoroval.StartStep(ctx, name)` and `zoroval.StartTool(ctx, name, arguments)`. For internal background helpers (title generators, intent routers returning control JSON, topic or memory workers), pass `zoroval.Ignore(ctx)` or use an untraced client.
   - Stop cleanly: Go does not run `defer` when a process is stopped by a signal. Catch `os.Interrupt` and `syscall.SIGTERM` with `signal.NotifyContext`, call `server.Shutdown(wait)`, and then call `zoroval.Shutdown(wait)` with a fresh timeout context (it waits at most 5 seconds). In serverless handlers, call `zoroval.Flush(ctx)` before returning.
5. If no local key is configured, run `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest login`. With a `ZOROVAL_SETUP` value it connects on its own. Without one, ask the developer to open the printed link, sign in, check the code and approve. The key goes into the git-ignored `.env` with mode 600 (override with `--env-file` or `--file`, and pick a service folder with `--root`). If `.env` is not git-ignored, the command refuses: show the `.gitignore` diff, get a yes, run it again.
6. Run `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest doctor` and confirm the required checks pass: `key`, `gateway`, `test trace`, `test trace processed` and `grouping`. (`key loading` warns when the key is in `.env` rather than the shell environment, and `first trace received` warns until the app sends its first real trace.) Setup is complete once the test trace passes. Zoroval opens the project as Pending and switches it to Connected when the app sends its first real trace, which happens when the developer runs or deploys the app. Do not wait for app traffic.
7. Report the changed files, what doctor proved, and the rollback: restore the files and run `go run github.com/zoroval/zoroval-go/cmd/zoroval@latest logout`.

## Production

Zoroval focuses on production traffic so Review surfaces real user failures rather than development noise. If you want to test staging separately, create a separate Zoroval project for staging.

Use these steps for an authorized deployment to the same Zoroval project and ingest endpoint.

1. Use the host's configured `ZOROVAL_INGEST_KEY` if it is already set.
2. Otherwise, transfer only the verified `ZOROVAL_INGEST_KEY` from `.env`, `.env.local` or `.dev.vars` directly to the host's secret or environment variable interface. Never print, log or commit the value, or put it in a tracked file.

Use `login --replace` and browser approval only if the developer explicitly requests a separate production key or a different Zoroval project. Follow section 9 of the setup skill for that flow.

## Without the SDK

Any other language or tool: any OpenTelemetry exporter can send OTLP/HTTP (protobuf or JSON, zstd or gzip) to `https://ingest.zoroval.com/v1/traces` with the header `Authorization: Bearer <ingest key>`. Set `gen_ai.conversation.id` (or `session.id`) on spans to group a chat.
