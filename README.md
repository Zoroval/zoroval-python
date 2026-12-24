# zoroval

The Zoroval Python SDK. It sends your LLM app's traces to Zoroval as whole conversations.

- One line to start. OpenAI and Anthropic calls are traced automatically.
- One trace per conversation.
- Safe for production: never raises into your code; trace serialization, redaction, and HTTP delivery run in the background. See [Performance and reliability](#performance-and-reliability).
- Keeps your current tracing. No rip and replace.

## Install and set up

```bash
pip install zoroval
zoroval login      # opens the browser; writes your key to the git-ignored .env
zoroval doctor     # checks that a trace arrived
```

Using a coding agent? Point it at [get-started.md](https://github.com/Zoroval/zoroval-python/blob/main/get-started.md).

## Works with what you already use

Add Zoroval beside your current tools. They keep working as before.

| You use | With Zoroval |
|---|---|
| Langfuse | Keep it. Zoroval reads the same traces, with no second wrapper and no duplicate spans. Langfuse sessions become Zoroval conversations. You can also upload a Langfuse export in the app. |
| OpenTelemetry | Zoroval joins your existing setup. Only LLM spans come to Zoroval. You can also add Zoroval as a second exporter in your Collector. |
| LangChain, LlamaIndex and other OpenInference frameworks | Keep your instrumentors. Their sessions group into conversations. |
| OpenLLMetry (Traceloop) | Keep it. Zoroval reads its spans. |
| LangSmith | Runs beside it. |
| TypeScript or JavaScript apps that call OpenAI | Use the npm package: `npm install zoroval`, then `npx zoroval login`. Works on Node.js, Next.js, Vercel and Cloudflare Workers. |
| Vercel AI SDK and other TypeScript providers | Send OpenTelemetry traces to Zoroval from `instrumentation.ts`. [get-started.md](https://github.com/Zoroval/zoroval-python/blob/main/get-started.md) shows how. |
| gunicorn, uvicorn, Celery, serverless | Works with no extra setup. In serverless handlers, call `zoroval.flush()` at the end. |

Your coding agent finds what you use and sets up the right path.

## Use

```python
import zoroval
from openai import OpenAI

zoroval.init()  # reads ZOROVAL_INGEST_KEY
client = OpenAI()

def handle_message(chat_id: str, user_id: str, text: str) -> str:
    with zoroval.conversation(chat_id, user_id=user_id):
        with zoroval.turn(input=text) as turn:
            reply = client.chat.completions.create(model="gpt-5", messages=history(chat_id, text))
            answer = reply.choices[0].message.content
            turn.set_output(answer)
            return answer
```

Agents and batch jobs that are not chats use `zoroval.trace()`:

```python
@zoroval.tool
def search_orders(customer_id: str) -> list: ...

@zoroval.step
def plan(goal: str) -> list: ...

with zoroval.trace("nightly-report"):
    plan("summarize yesterday")
```

Internal background helpers (title generators, intent routers returning control JSON, topic or memory workers) use `zoroval.ignore()`, which works as a sync/async context manager or decorator and overrides any active `conversation()` or `turn()`:

```python
with zoroval.ignore():
    title = client.chat.completions.create(model="gpt-5-mini", messages=title_messages)

@zoroval.ignore
async def extract_topics(text: str):
    return await async_client.chat.completions.create(model="gpt-5-mini", messages=...)
```

OpenTelemetry's `suppress_instrumentation()` is also honored automatically. If you want ungrouped model calls dropped by default instead of exported, opt in with `zoroval.init(capture_ungrouped=False)` (or `ZOROVAL_CAPTURE_UNGROUPED=false`). Calls inside `conversation()`, `trace()`, any active parent span, with an inherited `gen_ai.conversation.id`/`session.id`, or chained with `previous_response_id` are still captured; skipped calls are counted in `zoroval.status()["skipped_ungrouped"]`.

Automated, scheduled, and synthetic test runs can be labeled with `kind="automated"` (also accepts `"scheduled"` and `"test"`, normalized case-insensitively to `zoroval.run.kind="automated"`):

```python
with zoroval.conversation(run_id, kind="automated"):
    with zoroval.turn(input=prompt): ...
```

This keeps automated traffic separate without setting `zoroval.test`, which is reserved for `zoroval doctor`. You can also pass `kind="automated"` to `zoroval.turn()` or `zoroval.trace()`, or use `zoroval.automated()` as a context manager or decorator.

## API

| Call | What it does |
|---|---|
| `zoroval.init(*, hash_user_id=False, user_id_salt=None, capture_ungrouped=True, ...)` | Starts tracing. Safe to call twice. |
| `zoroval.conversation(id, *, user_id=None, kind=None)` | Every turn inside joins one trace. |
| `zoroval.turn(input=None, *, kind=None)` | One user turn. |
| `zoroval.trace(name=None, *, kind=None)` | One run of an agent or job. |
| `@zoroval.step`, `@zoroval.tool` | A custom step or tool run. |
| `zoroval.automated(kind="automated")` / `@zoroval.automated` | Marks spans in a block or function with `zoroval.run.kind="automated"` (sync or async). |
| `zoroval.ignore()` / `@zoroval.ignore` | Suppresses tracing for a block or function (sync or async), even inside `conversation()`. |
| `zoroval.flush()` | Sends what is queued. Call it at the end of serverless handlers, and `zoroval.flush(60)` at the end of batch jobs. |

Settings: `ZOROVAL_INGEST_KEY`, `ZOROVAL_SERVICE_NAME`, `ZOROVAL_ENVIRONMENT`, `ZOROVAL_RELEASE`, `ZOROVAL_SAMPLE_RATE`, `ZOROVAL_ENABLED`, `ZOROVAL_CAPTURE_UNGROUPED`, `ZOROVAL_HASH_USER_ID`, `ZOROVAL_USER_ID_SALT`.

## Performance and reliability

Tracing is non-blocking and fail-open. On the request path, the SDK copies only the message payload references and delegates trace building, built-in redaction, and HTTP delivery to a background thread. Under sustained backpressure or network outages, the oldest queued traces are dropped rather than blocking your app, and counted in `zoroval.status()`.

Operational details to keep in mind:

- **Shared OpenTelemetry provider:** If your app registers its own OpenTelemetry provider or attaches a custom span processor, prompts are processed synchronously on the call path so downstream exporters receive complete, redacted spans.
- **Custom `redact` functions:** User-supplied `redact` callbacks run synchronously on the calling thread (so they can access request context) and add their own execution time to the call.
- **GIL contention on large payloads:** Because Python threads share the GIL, heavy background redaction on very large prompts (for example, 1 MB payloads with `redact="basic"`) can add brief CPU contention across threads.
- **Flushing and process exit:** `zoroval.flush()` and process exit wait up to 5 seconds by default for queued traces. For batch jobs with large volumes, call `zoroval.flush(60)` before exiting; any unsent traces are logged and counted in `zoroval.status()`.

Each model call span records `zoroval.sdk.overhead_us` (microseconds spent in the SDK on the call path). To benchmark call-path overhead in your own environment, run [benchmarks/call_overhead.py](https://github.com/Zoroval/zoroval-python/blob/main/benchmarks/call_overhead.py).

## Privacy

Prompts, outputs, and tool calls are sent as captured unless redaction is enabled.

**Built-in redaction** is off by default. Enable it with:

```python
zoroval.init(redact="basic")
```

Before data leaves your app, built-in redaction replaces the following patterns in-process:

| Pattern | Label |
|---|---|
| Luhn-validated payment card numbers (13 to 19 digits) | `[CARD]` |
| Email addresses | `[EMAIL]` |
| International phone numbers with `+` and country code (e.g., `+91 98765 43210`), plus 10-digit Indian mobile numbers when preceded by a phone label or stored under a phone-related key | `[PHONE]` |
| Verhoeff-validated 12-digit Aadhaar numbers | `[AADHAAR]` |
| PAN numbers | `[PAN]` |
| Known API keys and tokens (OpenAI, Anthropic, Stripe, Razorpay, GitHub, GitLab, AWS, Slack, Google, Hugging Face, npm, SendGrid, Zoroval), JWTs, bearer tokens, and private keys | `[SECRET]` |

Matches handle spaces, hyphens, line breaks, and full-width or Indian-script digits. Bare numeric IDs without phone context (such as `{"id": "9876543210"}`) and 12-digit identifiers under order/tracking keys (such as `order_id`, `pnr`, `invoice`, `awb`, `tracking`) are preserved. Numeric values are left untouched unless stored under a phone, card, or Aadhaar key.

Pattern-based redaction does not detect names, street addresses, health records, bank accounts, UPI IDs, or local landlines without a country code. Because matching is pattern-based, unusual formats may be missed and IDs matching card or Aadhaar checksums may be redacted.

**Custom redaction:** Pass `zoroval.init(redact=fn)` to scrub prompts, outputs, and tool calls with your own function, or `zoroval.init(redact=["basic", fn])` to run built-in redaction first. If `fn` raises or returns `None`, that field is dropped rather than sent raw.

- Redaction also applies to metadata, error messages, stop sequences, and standard prompt/output attributes on third-party LLM spans. Conversation IDs, tags, and span names are sent as provided.
- **User ID hashing** is off by default: user IDs are sent as provided unless you opt in with `zoroval.init(hash_user_id=True)` or `ZOROVAL_HASH_USER_ID=true` (accepts `1`, `true`, `yes`, `on`, case-insensitive). When enabled, user IDs are hashed locally with HMAC-SHA256 to a deterministic `u_<16 hex>` identifier before leaving your process. Already-hashed `u_<16 hex>` values pass through unchanged. Configure a custom stable salt with `user_id_salt` or `ZOROVAL_USER_ID_SALT`; otherwise the default salt `"zoroval:user_id:v1"` is used. The salt is never derived from `ZOROVAL_INGEST_KEY`.
- When no explicit `user_id` is set on the active conversation, turn, trace, or parent span, the OpenAI wrapper falls back to request `user` or `safety_identifier` and the Anthropic wrapper falls back to `metadata.user_id` (passing them through the same hashing helper). An explicit `user_id` always takes precedence.
- GenAI log events are disabled while redaction is enabled.
- Built-in redaction runs in-process on the background thread (zero overhead when disabled); custom `redact` functions run on the calling thread. See [Performance and reliability](#performance-and-reliability).
- Only LLM spans are exported. Your app's HTTP, database, and other spans stay in your existing observability stack.

## License

Apache-2.0. See [LICENSE](https://github.com/Zoroval/zoroval-python/blob/main/LICENSE).
