# Changelog

## 0.6.0

- Add `ignore()` context manager and decorator to suppress tracing for internal background LLM calls (title generators, routers, topic or memory workers).
- Add opt-in `capture_ungrouped` option (default `True` for compatibility; `False` drops ungrouped calls).
- Add `doctor` output and test trace attributes for clearer onboarding checks.
- Add automated run kind support (`zoroval.run.kind` via `automated_run()` / `run_kind`) for scheduled jobs, canaries, and batch runs.
- Sync `get-started.md` and `skills/setup/SKILL.md` with `https://zoroval.com/get-started.md`.

## 0.5.0

- Opt-in local HMAC-SHA256 `user_id` hashing (off by default): enable with `hash_user_id=True` or `ZOROVAL_HASH_USER_ID=1`, with optional `user_id_salt` / `ZOROVAL_USER_ID_SALT` (defaults to `"zoroval:user_id:v1"`). Outputs stable `u_<16hex>` pseudonyms shared across Zoroval SDKs.
- Automatic provider fallback capture for OpenAI (`user` / `safety_identifier`) and Anthropic (`metadata.user_id`) when no explicit `user_id` is set in context.

## 0.4.0

- Model calls no longer wait for tracing work. Prompts, outputs, tool calls, turn inputs and metadata are copied during the call, then built, redacted and serialized on the export thread. Before the request leaves, the SDK now typically adds less than 1 ms, also for a 1 MB prompt with redaction on (it was over 100 ms).
- When another span processor reads the same spans, the app brings its own TracerProvider, or it has its own `redact` function, content is still processed during the call, so other exporters get the same redacted spans as before.
- Built-in redaction of other tools' spans runs on the export thread.
- Your own `redact` function still runs during the call, on the calling thread.
- Each model call's span carries `zoroval.sdk.overhead_us`, the time the SDK took inside that call.
- When large prompts arrive faster than they can be redacted, the oldest traces are dropped and counted in `spans_dropped`. Before, the app's calls were slowed instead.
- `redact` now also covers the error message of a failed Responses reply, `set_error("text")` and stop sequences. Your own `redact` function now also gets metadata and error messages, as the built-in did.
- Fixed: when an app's first calls ended at the same moment on several threads, more than one export thread could start, and `flush()` or `shutdown()` could return before every trace was sent.
- `benchmarks/call_overhead.py` measures what the SDK adds to a call.
- Fixed: with OpenTelemetry 1.30 to 1.34, GenAI log events (prompts and replies from instrumentors that log them) were never sent.
- When `shutdown()` or the process exit runs out of time, one log line says how many spans were lost, and all of them are counted in `spans_failed`. Batch jobs should call `zoroval.flush(60)` before they end.

## 0.3.2

- Fixed: with OpenTelemetry 1.46 or newer, an app that set its own LoggerProvider after `zoroval.init()` was refused and its log exporters received nothing. They receive log records again, as with older versions.

## 0.3.1

- OpenAI Responses: built-in tool calls (web search, file search, code interpreter, MCP and others) are recorded as tool calls with their query or arguments, in the output and in the input history. Before, only their type was kept.
- OpenAI Responses: one output message per output item, the same messages the app's history makes when it sends those items back, so a reply is not shown twice.
- OpenAI built-in tools: their results (web search sources, file search results, code output, MCP output) are recorded as tool results with the call's id. Web search arguments keep the query, not the sources. Images and other inline base64 are left out.
- Reasoning from OpenAI-compatible providers is recorded: DeepSeek `reasoning_content`, OpenRouter `reasoning` and `reasoning_details`, in replies and in streams.
- Citations are kept on text: OpenAI `annotations` and Anthropic `citations`, in the output and in the history.
- Groq streams: token usage is read from `x_groq` when the chunk has no usage of its own.
- `gen_ai.provider.name` follows the base URL for compatible providers (Groq, DeepSeek, OpenRouter, Mistral, xAI, Gemini, Bedrock and others) instead of always `openai`. Anthropic on Bedrock and Vertex is named for them.
- Anthropic server tools (web search, web fetch, code execution) and MCP tools: calls and their results are recorded, streamed and not.
- Anthropic: `input_tokens` is now the whole prompt, including cache reads and cache writes, as in the OpenTelemetry GenAI conventions. Cache reads and writes are still sent on their own.
- Anthropic: a tool result made of text blocks is recorded as one text.
- Streams read through `with_raw_response` or `with_streaming_response` (OpenAI and Anthropic) now record their reply. The OpenAI Agents SDK's streamed runs and LangChain's ChatAnthropic streams used this path and lost it.
- No second span when OpenInference's LangChain or LlamaIndex instrumentor already records the call. A direct client call inside a tool is still recorded.
- `zoroval.init()` creates an OpenTelemetry LoggerProvider when the app has none, so instrumentors that send content as log events (OpenTelemetry botocore, google-genai) are exported. An app that sets its own LoggerProvider later keeps its exporters. Not done when `redact` is set.
- LiteLLM with `callbacks=["otel"]`: streamed calls keep their conversation, so one chat is no longer split into several traces. Their spans are made as before.
- `zoroval detect`: LangChain, LlamaIndex and OpenAI Agents SDK apps, and Pydantic AI apps on OpenAI or Anthropic, get `zoroval.init()` in their plan; OpenLLMetry instrumentors for more providers are recognised; a Gemini (google-genai) app gets `zoroval.init()` and the instrumentor to add.

## 0.3.0

- Breaking: `capture_content` is removed. If an app still passes `capture_content=False` or sets `ZOROVAL_CAPTURE_CONTENT` to off, tracing stays off with a log line until you remove it, so an upgrade never starts sending content the app had turned off. `capture_content=True` has no effect. Use `redact` to clean content before it is sent.
- New: built-in redaction, off by default. `zoroval.init(redact="basic")` replaces card numbers, emails, phone numbers, Aadhaar, PAN and API keys with labels. `redact=["basic", fn]` runs it before your own function.
- `zoroval.status()` reports `redact` in place of `capture_content`.
- A value that cannot be turned into JSON is now dropped from that field instead of skipping the span.
