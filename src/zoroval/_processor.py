"""The Zoroval span processor: GenAI filter, conversation stamping, head sampling, a queue capped
in bytes, a background export thread, bounded flush and shutdown, and fork safety.

Batch lifecycle: queued, sending, then sent; split in two (413, or a timeout on a slow uplink);
put back at the front of the queue (retries used up while the gateway is down, until the batch
is `_MAX_BATCH_AGE_S` old, or the gateway asked for a pause); or dropped. The exporter itself is
`running`, `paused(until)` after a long Retry-After, or `backing_off(until)` after a failed batch:
while held it sends nothing and the queue keeps filling under its caps (oldest dropped first).

It replaces OpenTelemetry's BatchSpanProcessor for Zoroval's export. It sits on the app's
TracerProvider beside any other processors, so the app's own exporters are untouched.
"""

from __future__ import annotations

import copy
import hashlib
import os
import threading
import time
import weakref
from collections import OrderedDict, deque
from typing import Any, Deque, Iterable, Optional

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from . import _context
from ._config import Config
from ._deferred import AWAITED, HURRIED, RELAXED, Deferred, breathe, set_pace, start_slice
from ._json import apply_redact
from ._transport import WIRE_MARGIN, Transport, uuid7
from ._util import COUNTERS, internal_error, log_once, logger
from ._version import SCOPE_NAME

GENAI_SCOPE_PREFIXES = (
    SCOPE_NAME,
    "langfuse",
    "openinference",
    "traceloop",
    "opentelemetry.instrumentation.openai",
    "opentelemetry.instrumentation.anthropic",
    "opentelemetry.instrumentation.langchain",
    "opentelemetry.instrumentation.llamaindex",
    "opentelemetry.instrumentation.bedrock",
    "opentelemetry.instrumentation.vertexai",
    "opentelemetry.instrumentation.google_genai",
    "opentelemetry.instrumentation.mistralai",
    "opentelemetry.instrumentation.groq",
    "opentelemetry.instrumentation.cohere",
    "opentelemetry.instrumentation.ollama",
    "opentelemetry.instrumentation.crewai",
    "opentelemetry.instrumentation.mcp",
    "com.anthropic.sdk",
    "openai.agents",
    "litellm",
)
GENAI_ATTR_PREFIXES = ("gen_ai.", "zoroval.", "langfuse.", "llm.", "openinference.", "traceloop.")

# Content other tools put on their spans. Run through the redact hook before export when one is set.
CONTENT_ATTR_PREFIXES = (
    "gen_ai.prompt", "gen_ai.completion", "gen_ai.input.messages", "gen_ai.output.messages",
    "gen_ai.system_instructions", "gen_ai.tool.call.arguments", "gen_ai.tool.call.result",
    "llm.input_messages", "llm.output_messages", "llm.prompts", "input.value", "output.value",
    "langfuse.observation.input", "langfuse.observation.output", "langfuse.trace.input",
    "langfuse.trace.output", "traceloop.entity.input", "traceloop.entity.output",
    "llm.prompt_template.variables", "retrieval.documents", "reranker.input_documents",
    "reranker.output_documents", "reranker.query", "embedding.embeddings", "message.content",
)

# Conversation ids other instrumentations set (design 6.5 "inherited").
INHERITED_CONVERSATION_KEYS = (
    "zoroval.conversation.id", "gen_ai.conversation.id", "session.id", "langfuse.session.id",
    "anthropic.session.thread.id",
)

_MAX_NOTES = 50_000
_BATCH_BUDGET_S = 30.0          # retries for one batch; grows to 1.5 request timeouts for big bodies
_MAX_BATCH_AGE_S = 3600.0       # a failing batch is kept this long; the byte and span caps still drop the oldest
_MAX_REQUEUES: Optional[int] = None   # optional extra cap on requeues per batch; None means age only
_MIN_BATCH_BYTES = 64 * 1024    # timeouts halve the batch size down to this
_GROW_AFTER_OK = 4              # sends in a row before a halved batch size doubles again
_LIVE: "weakref.WeakSet[ZorovalSpanProcessor]" = weakref.WeakSet()


def _is_generation_span(span: ReadableSpan, attrs: dict[str, Any]) -> bool:
    if attrs.get("zoroval.observation.type") == "trace" or attrs.get("zoroval.grouping") == "not_chat":
        return False
    if attrs.get("zoroval.observation.type") == "generation":
        return True
    if attrs.get("gen_ai.operation.name") in ("chat", "text_completion", "generate_content"):
        return True
    if attrs.get("openinference.span.kind") == "LLM":
        return True
    if attrs.get("langfuse.observation.type") == "generation":
        return True
    return False


def is_genai_span(span: ReadableSpan) -> bool:
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    if scope and scope.startswith(GENAI_SCOPE_PREFIXES):
        return True
    attrs = span.attributes or {}
    return any(key.startswith(GENAI_ATTR_PREFIXES) for key in attrs)


def sample_keep(key: str, rate: float) -> bool:
    """Deterministic head sampling: the same key always gets the same answer."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()
    return int.from_bytes(digest[:8], "big") < int(rate * (1 << 64))


def sample_key(conversation_id: Optional[str], trace_id: int) -> str:
    if conversation_id:
        return "c:" + conversation_id
    return "t:" + format(trace_id, "032x")


def inherited_conversation(attributes: Any) -> Optional[str]:
    if not attributes:
        return None
    for key in INHERITED_CONVERSATION_KEYS:
        value = attributes.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def estimate_size(span: ReadableSpan) -> int:
    size = 160 + len(span.name or "")
    for key, value in (span.attributes or {}).items():
        size += len(key) + 8
        if isinstance(value, str):
            size += len(value)
        elif isinstance(value, (list, tuple)):
            size += sum(len(v) if isinstance(v, str) else 8 for v in value)
        else:
            size += 8
    for event in span.events or ():
        size += 32 + len(event.name)
        for key, value in (event.attributes or {}).items():
            size += len(key) + (len(value) if isinstance(value, str) else 8)
    return size


class _Bounded(OrderedDict):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def put(self, key: Any, value: Any) -> None:
        self[key] = value
        if len(self) > self.limit:
            self.popitem(last=False)


_Item = tuple  # (span, extras, estimated size, content still to process or None)


class _Scrub:
    """Another tool's span, to go through the redact hook on the export thread."""

    __slots__ = ("_processor",)

    def __init__(self, processor: "ZorovalSpanProcessor") -> None:
        self._processor = processor

    def finish(self, span: ReadableSpan, cfg: Config) -> ReadableSpan:
        return self._processor._scrub(span)


class _Batch:
    """Spans sent together under one batch id. A requeued batch keeps its id: the gateway dedupes
    a resend, and a subset under the same id is safe because spans are deduped by id downstream."""

    __slots__ = ("items", "batch_id", "born", "size", "requeues")

    def __init__(self, items: Deque[_Item], batch_id: str, born: Optional[float] = None,
                 requeues: int = 0) -> None:
        self.items = items
        self.requeues = requeues
        self.batch_id = batch_id
        self.born = time.monotonic() if born is None else born
        self.size = sum(item[2] for item in items)

    def halves(self) -> list["_Batch"]:
        items = list(self.items)
        half = len(items) // 2
        return [_Batch(deque(items[:half]), uuid7(), self.born, self.requeues),
                _Batch(deque(items[half:]), uuid7(), self.born, self.requeues)]


class ZorovalSpanProcessor(SpanProcessor):
    def __init__(self, cfg: Config, transport: Transport, *, filter_spans: bool = True,
                 skip_content_when_sampled_out: bool = False) -> None:
        self.cfg = cfg
        self.transport = transport
        self.filter_spans = filter_spans
        self.skip_content_when_sampled_out = skip_content_when_sampled_out
        self._notes = _Bounded(_MAX_NOTES)          # span id -> conversation id (inherited or explicit)
        self._run_kinds = _Bounded(_MAX_NOTES)      # span id -> run kind ("automated")
        self._suppressed = _Bounded(_MAX_NOTES)     # span id -> True (native child of our generation)
        self._generations = _Bounded(_MAX_NOTES)    # our generation span ids
        # span id -> its content still to process. The span itself holds the only strong reference.
        self._deferred: "weakref.WeakValueDictionary[int, Deferred]" = weakref.WeakValueDictionary()
        self._own_redact = "function" in (cfg.redact_mode or ("function" if cfg.redact else ""))
        self.own_provider: Any = None               # the TracerProvider, when Zoroval created it
        self._init_runtime()
        _LIVE.add(self)

    # ------------------------------------------------------------------ lifecycle

    def _init_runtime(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._starting = threading.Lock()           # held while the export thread is being started
        self._queue: Deque[_Item] = deque()
        self._retry: Deque[_Batch] = deque()       # batches put back; older than everything in _queue
        self._retry_spans = 0
        self._queue_bytes = 0                       # both deques
        self._batch_limit = self.cfg.max_batch_bytes
        self._ok_streak = 0
        self._enqueued = 0
        self._completed = 0
        self._in_flight = 0                         # taken by the export thread, in no counter yet
        self._given_up = False                      # shutdown ran out of time and counted what was left
        self._flush_requested = False
        self._flush_waiters = 0
        self._stopping = False
        self._stopped = False
        self._hard_deadline = float("inf")
        self._thread: Optional[threading.Thread] = None
        self._pid = os.getpid()

    def _after_fork_in_child(self) -> None:
        """Called in a forked child. The parent's queued spans stay with the parent."""
        self._init_runtime()
        self.transport.after_fork()

    def _ensure_worker(self) -> None:
        if self._pid != os.getpid():
            self._after_fork_in_child()
        if self._thread is not None and self._thread.is_alive():
            return
        # The app's first calls can end at the same moment on several threads: one of them starts it.
        if not self._starting.acquire(blocking=False):
            return
        try:
            if not self._stopping and (self._thread is None or not self._thread.is_alive()):
                thread = threading.Thread(target=self._run, name="zoroval-export", daemon=True)
                thread.start()
                self._thread = thread
        finally:
            self._starting.release()

    # ------------------------------------------------------------------ content processed later

    def _only_reader(self) -> bool:
        """True when no other span processor sees our spans: Zoroval made the provider, and nobody
        added a processor or an attribute length limit to it. Checked per call: one may join later."""
        provider = self.own_provider
        if provider is None or self._stopped:
            return False
        try:
            if provider._span_limits.max_span_attribute_length is not None:
                return False
            return all(p is self or (isinstance(p, ZorovalSpanProcessor) and p._stopped)
                       for p in provider._active_span_processor._span_processors)
        except AttributeError:   # another OpenTelemetry version: capture at once, as with other exporters
            return False

    def deferred(self, span: Any) -> Optional[Deferred]:
        """Where to keep this span's content until the export thread processes it. None: do it now,
        because another exporter reads the span when it ends and must find its (redacted) content, or
        because the app has its own redact function, which may read thread-local or other call state."""
        if self._own_redact or not self._only_reader():
            return None
        span_id = span.get_span_context().span_id
        found = self._deferred.get(span_id)
        if found is None:
            found = span._zoroval_deferred = self._deferred[span_id] = Deferred()
        return found

    def reclaim(self, span: Any) -> list:
        """At span end: the processed content, if another exporter joined since it was captured."""
        span_id = span.get_span_context().span_id
        if span_id not in self._deferred or self._only_reader():
            return []
        found = self._deferred.pop(span_id, None)
        return found.captured(self.cfg) if found is not None else []

    # ------------------------------------------------------------------ SpanProcessor hooks

    def register_generation(self, span: Any) -> None:
        try:
            self._generations.put(span.get_span_context().span_id, True)
        except Exception as error:  # noqa: BLE001
            internal_error("register_generation", error)

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        try:
            scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
            span_id = span.context.span_id
            if _context.is_ignored(parent_context):
                self._suppressed.put(span_id, True)
                return
            parent = span.parent
            if scope != SCOPE_NAME and parent is not None and parent.span_id in self._generations:
                # The provider SDK's own span for the same call (for example the Anthropic
                # client's built-in span). Our generation span already covers it.
                self._suppressed.put(span_id, True)
                return
            if scope == SCOPE_NAME:
                return
            parent_span = None
            conversation = _context.current_conversation_id()
            if conversation is None:
                parent_span = otel_trace.get_current_span(parent_context)
                conversation = inherited_conversation(getattr(parent_span, "attributes", None))
            if conversation is None:
                conversation = inherited_conversation(span.attributes)
            if conversation is not None:
                self._notes.put(span_id, conversation)
            run_kind = _context.current_run_kind()
            if run_kind is None:
                if parent_span is None:
                    parent_span = otel_trace.get_current_span(parent_context)
                parent_attrs = getattr(parent_span, "attributes", None)
                if parent_attrs:
                    parent_kind = parent_attrs.get(_context.RUN_KIND)
                    if isinstance(parent_kind, str) and parent_kind.strip().lower() in _context.AUTOMATED_RUN_KINDS:
                        run_kind = "automated"
            if run_kind is not None:
                self._run_kinds.put(span_id, run_kind)
        except Exception as error:  # noqa: BLE001
            internal_error("on_start", error)

    def on_end(self, span: ReadableSpan) -> None:
        try:
            self._on_end(span)
        except Exception as error:  # noqa: BLE001
            internal_error("on_end", error)

    def _on_end(self, span: ReadableSpan) -> None:
        if self._stopped:
            return
        COUNTERS.add("spans_seen")
        span_id = span.context.span_id
        note = self._notes.pop(span_id, None)
        run_kind_note = self._run_kinds.pop(span_id, None)
        work: Any = self._deferred.pop(span_id, None)
        suppressed = self._suppressed.pop(span_id, None)
        if suppressed or _context.is_ignored():
            COUNTERS.add("spans_filtered")
            return
        if self.filter_spans and not is_genai_span(span):
            COUNTERS.add("spans_filtered")
            return
        attrs = span.attributes or {}
        explicit = attrs.get("zoroval.conversation.id")
        conversation = explicit if isinstance(explicit, str) else (note or inherited_conversation(attrs))
        if not self.cfg.capture_ungrouped and _is_generation_span(span, attrs):
            has_parent = span.parent is not None and span.parent.is_valid
            has_previous_response = bool(attrs.get("gen_ai.openai.previous_response_id"))
            if not conversation and not has_parent and not has_previous_response:
                COUNTERS.add("skipped_ungrouped")
                log_once(
                    "skipped-ungrouped",
                    "zoroval: skipped an ungrouped LLM call because capture_ungrouped is False. "
                    "Wrap chat handlers in zoroval.conversation(chat_id), non-chat jobs in zoroval.trace(name), "
                    "or internal helpers in zoroval.ignore().",
                )
                return
        if not sample_keep(sample_key(conversation, span.context.trace_id), self.cfg.sample_rate):
            COUNTERS.add("spans_sampled_out")
            return
        extras = None
        if note and "zoroval.conversation.id" not in attrs and "gen_ai.conversation.id" not in attrs:
            extras = {"gen_ai.conversation.id": note}
        if run_kind_note and _context.RUN_KIND not in attrs:
            if extras is None:
                extras = {}
            extras[_context.RUN_KIND] = run_kind_note
        size = estimate_size(span)
        if work is not None:
            size += work.size
        elif self._own_redact:
            span = self._scrub(span)
            size = estimate_size(span)
        elif self.cfg.redact is not None and span.instrumentation_scope is not None \
                and span.instrumentation_scope.name != SCOPE_NAME:
            work = _Scrub(self)
        self._enqueue(span, extras, size, work)

    def _scrub(self, span: ReadableSpan) -> ReadableSpan:
        """Other tools' spans carry content under their own keys. Run the redact hook on it, on a
        copy, so the app's other exporters still see the original span."""
        cfg = self.cfg
        scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
        if scope == SCOPE_NAME or cfg.redact is None:
            return span
        attrs = dict(span.attributes or {})
        hits = [key for key in attrs if key.startswith(CONTENT_ATTR_PREFIXES)]
        events = [event for event in span.events or () if not event.name.startswith("gen_ai.")]
        if not hits and len(events) == len(span.events or ()):
            return span
        for key in hits:
            breathe()
            value, changed, ok = apply_redact(cfg.redact, attrs[key])
            if not ok:
                del attrs[key]
            else:
                attrs[key] = value
            if changed:
                attrs["zoroval.redacted"] = True
        clean = copy.copy(span)
        clean._attributes = attrs  # type: ignore[attr-defined]
        clean._events = events  # type: ignore[attr-defined]
        return clean

    def _enqueue(self, span: ReadableSpan, extras: Optional[dict], size: int, work: Any = None) -> None:
        if self._pid != os.getpid():
            self._after_fork_in_child()
        with self._cond:
            self._queue.append((span, extras, size, work))
            self._queue_bytes += size
            self._enqueued += 1
            dropped = self._drop_oldest_locked()
            if self._queue_bytes >= self._batch_limit or len(self._queue) >= self.cfg.max_batch_spans:
                self._cond.notify_all()
        COUNTERS.add("spans_queued")
        self._report_dropped(dropped)
        self._ensure_worker()

    def _settle(self, counter: str, count: int = 1) -> None:
        """Count spans the export thread is done with. Once shutdown gave up, it has counted them."""
        with self._cond:
            if not self._given_up:
                self._in_flight -= count
                COUNTERS.add(counter, count)

    def _pending_spans(self) -> int:
        return len(self._queue) + self._retry_spans

    def _drop_oldest_locked(self) -> int:
        """Enforce the byte and span caps by dropping the oldest spans (requeued batches first)."""
        dropped = 0
        while (self._queue or self._retry) and (self._queue_bytes > self.cfg.max_queue_bytes
                                                or self._pending_spans() > self.cfg.max_queue_spans):
            if self._retry:
                batch = self._retry[0]
                item = batch.items.popleft()
                batch.size -= item[2]
                self._retry_spans -= 1
                if not batch.items:
                    self._retry.popleft()
            else:
                item = self._queue.popleft()
            self._queue_bytes -= item[2]
            self._completed += 1
            dropped += 1
        return dropped

    def _report_dropped(self, dropped: int) -> None:
        if dropped:
            COUNTERS.add("spans_dropped", dropped)
            self.transport.report_dropped(dropped)
            log_once("queue-full", "zoroval: the export queue is full; the oldest spans are being dropped. "
                     "See zoroval.status() for counts.")

    def _put_back(self, *batches: _Batch) -> int:
        """Put batches back at the front of the queue, under the caps. Returns the spans put back."""
        count = 0
        with self._cond:
            if self._given_up:
                return 0
            for batch in reversed(batches):
                if batch.items:
                    self._retry.appendleft(batch)
                    self._retry_spans += len(batch.items)
                    self._queue_bytes += batch.size
                    count += len(batch.items)
            self._in_flight -= count
            dropped = self._drop_oldest_locked()
        self._report_dropped(dropped)
        return count

    # ------------------------------------------------------------------ export thread

    def _take_batch(self) -> Optional[_Batch]:
        if self._retry:
            batch = self._retry.popleft()
            self._retry_spans -= len(batch.items)
            self._queue_bytes -= batch.size
            return batch
        items: Deque[_Item] = deque()
        size = 0
        while self._queue and len(items) < self.cfg.max_batch_spans:
            item = self._queue[0]
            if items and size + item[2] > self._batch_limit:
                break
            self._queue.popleft()
            self._queue_bytes -= item[2]
            size += item[2]
            items.append(item)
        return _Batch(items, uuid7()) if items else None

    def _next_batch(self) -> Optional[_Batch]:
        """Wait for work the exporter may send now. None means stop."""
        waited = False
        with self._cond:
            while True:
                pending = bool(self._queue or self._retry)
                if self._stopping and (not pending or time.monotonic() >= self._hard_deadline - 0.05):
                    self._cond.notify_all()
                    return None
                held = self.transport.hold_remaining()
                if held > 0:
                    # paused or backing off: send nothing; the queue keeps filling under its caps
                    if self._stopping and time.monotonic() + held >= self._hard_deadline:
                        self._cond.notify_all()
                        return None
                    self._cond.wait(held)
                    continue
                if (not waited and not self._stopping and not self._flush_requested and not self._retry
                        and self._queue_bytes < self._batch_limit
                        and len(self._queue) < self.cfg.max_batch_spans):
                    self._cond.wait(self.cfg.flush_interval)
                    waited = True
                    continue
                batch = self._take_batch()
                if not self._queue and not self._retry:
                    self._flush_requested = False
                if batch is not None:
                    self._in_flight = len(batch.items)
                    return batch
                waited = False

    def _hurry(self) -> int:
        """Does someone wait for the queue, or is it filling up?"""
        if self._flush_waiters > 0 or self._stopping:
            return AWAITED
        return HURRIED if self._queue_bytes > self.cfg.max_queue_bytes // 4 else RELAXED

    def _finish_content(self, batch: _Batch) -> bool:
        """Build, redact and serialize the content of a batch, once per span. False: out of time."""
        done: Deque[_Item] = deque()
        complete = True
        start_slice()
        while batch.items:
            item = batch.items[0]
            work = item[3] if len(item) > 3 else None
            if work is not None:
                if time.monotonic() >= self._hard_deadline - 0.05:
                    complete = False
                    break
                try:
                    span = work.finish(item[0], self.cfg)
                except Exception as error:  # noqa: BLE001  (never send a span that was not processed)
                    internal_error("finish_content", error)
                    self._settle("spans_failed")
                    batch.items.popleft()
                    continue
                item = (span, item[1], estimate_size(span), None)
            batch.items.popleft()
            done.append(item)
        done.extend(batch.items)
        batch.items = done
        batch.size = sum(item[2] for item in done)
        return complete

    def _run(self) -> None:
        set_pace(self._hurry)
        while True:
            batch = self._next_batch()
            if batch is None:
                return
            size = len(batch.items)
            put_back = 0
            try:
                put_back = self._export(batch)
            except Exception as error:  # noqa: BLE001
                internal_error("export", error)
                self._settle("spans_failed", self._in_flight)
            with self._cond:
                self._completed += size - put_back
                self._cond.notify_all()

    def _shrink(self, size: int) -> None:
        self._batch_limit = max(_MIN_BATCH_BYTES, min(self._batch_limit, size) // 2)
        self._ok_streak = 0

    def _sent_ok(self) -> None:
        self._ok_streak += 1
        if self._batch_limit < self.cfg.max_batch_bytes and self._ok_streak >= _GROW_AFTER_OK:
            self._batch_limit = min(self.cfg.max_batch_bytes, self._batch_limit * 2)
            self._ok_streak = 0

    def _export(self, batch: _Batch) -> int:
        """Send one batch. Returns how many of its spans went back to the queue."""
        count = len(batch.items)
        if not self.cfg.api_key or self.transport.fatal_reason:
            self._settle("spans_failed", count)
            return 0
        if not self._finish_content(batch):
            return self._put_back(batch)
        count = len(batch.items)
        if not count:
            return 0
        spans = [item[0] for item in batch.items]
        extras = {item[0].context.span_id: item[1] for item in batch.items if item[1]}
        raw = self.transport.encode_spans(spans, extras)
        body = self.transport.compress(raw)
        if len(body) > self.cfg.max_request_bytes - WIRE_MARGIN:
            if count == 1:
                self._settle("spans_failed")
                self.transport.report_dropped(1)
                log_once("span-too-large", "zoroval: one span was larger than the gateway limit after "
                         "compression and was dropped. Lower max_content_bytes.")
                return 0
            COUNTERS.add("batches_split")
            return self._put_back(*batch.halves())
        timeout = self.transport.request_timeout_for(len(body))
        budget = max(_BATCH_BUDGET_S, 1.5 * timeout)
        deadline = min(time.monotonic() + budget, self._hard_deadline)
        result = self.transport.send(self.cfg.traces_url, body, deadline=deadline, batch_id=batch.batch_id,
                                     timeout=timeout, split_on_timeout=count > 1)
        if result.ok:
            self._sent_ok()
            COUNTERS.add("batches_sent")
            self._settle("spans_exported", count - result.rejected)
            if result.rejected:
                self._settle("spans_rejected", result.rejected)
            return 0
        if (result.status == 413 or result.timeout) and count > 1:
            if result.timeout:
                # A slow uplink: send halves now, and smaller batches until sends succeed again.
                self._shrink(batch.size)
            COUNTERS.add("batches_split")
            return self._put_back(*batch.halves())
        if result.fatal:
            COUNTERS.add("batches_failed")
            self._settle("spans_failed", count)
            self.transport.report_dropped(count)
            with self._cond:
                lost = self._pending_spans()
                self._queue.clear()
                self._retry.clear()
                self._retry_spans = 0
                self._queue_bytes = 0
                self._completed += lost
            if lost:
                COUNTERS.add("spans_failed", lost)
            return 0
        if result.paused:
            return self._put_back(batch)   # the gateway asked for a pause: not this batch's fault
        if result.retryable and self._stopping:
            # Shutdown cut the retries short; shutdown counts what is left. Wait before trying again.
            if result.reason not in ("shutdown", "deadline"):
                self.transport.back_off(result.reason)
            return self._put_back(batch)
        if (result.retryable and time.monotonic() - batch.born < _MAX_BATCH_AGE_S
                and (_MAX_REQUEUES is None or batch.requeues < _MAX_REQUEUES)):
            batch.requeues += 1
            COUNTERS.add("batches_requeued")
            delay = self.transport.back_off(result.reason or "unreachable")
            log_once("requeued", "zoroval: could not deliver a batch (%s). Its spans stay queued and are "
                     "retried in %.1fs, then with growing waits.", result.reason, delay)
            return self._put_back(batch)
        COUNTERS.add("batches_failed")
        self._settle("spans_failed", count)
        self.transport.report_dropped(count)
        return 0

    # ------------------------------------------------------------------ flush and shutdown

    def force_flush(self, timeout_millis: int = 5000) -> bool:
        return self.flush(timeout_millis / 1000.0)

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every span queued before this call is sent or given up. Never raises."""
        try:
            deadline = time.monotonic() + max(timeout, 0.0)
            with self._cond:
                target = self._enqueued
                if self._completed >= target:
                    return True
                self._flush_requested = True
                self._cond.notify_all()
            self._ensure_worker()
            with self._cond:
                self._flush_waiters += 1
                try:
                    while self._completed < target:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return False
                        self._cond.wait(min(remaining, 0.25))
                finally:
                    self._flush_waiters -= 1
            return True
        except Exception as error:  # noqa: BLE001
            internal_error("flush", error)
            return False

    def shutdown(self, timeout: Optional[float] = None) -> None:
        """Send what is queued, then stop. Returns within `timeout` seconds (default 5)."""
        if self._stopped:
            return
        timeout = self.cfg.shutdown_timeout if timeout is None else timeout
        deadline = time.monotonic() + max(timeout, 0.0)
        try:
            with self._cond:
                self._hard_deadline = deadline
                self._stopping = True
                self._cond.notify_all()
            thread = self._thread
            if thread is not None and thread.is_alive() and self._pid == os.getpid():
                thread.join(max(deadline - time.monotonic() - 0.05, 0.0))
                if thread.is_alive():
                    self.transport.abort.set()
                    thread.join(0.1)
            with self._cond:
                left = self._pending_spans() + self._in_flight
                self._given_up = True
                self._queue.clear()
                self._retry.clear()
                self._retry_spans = 0
                self._queue_bytes = 0
                if left:
                    COUNTERS.add("spans_failed", left)
            if left:
                logger.warning("zoroval: %d span(s) were not sent within the %g s that shutdown waits, and are lost. "
                               "Call zoroval.flush() before exit with enough time, for example zoroval.flush(60).",
                               left, timeout)
            if thread is None or not thread.is_alive():
                self.transport.close()
        except Exception as error:  # noqa: BLE001
            internal_error("shutdown", error)
        finally:
            self._stopped = True

    def queue_state(self) -> dict[str, int]:
        with self._cond:
            return {"queue_spans": self._pending_spans(), "queue_bytes": self._queue_bytes}


def _after_fork_child() -> None:
    for processor in list(_LIVE):
        try:
            processor._after_fork_in_child()
        except Exception as error:  # noqa: BLE001
            internal_error("fork", error)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def live_processors() -> Iterable[ZorovalSpanProcessor]:
    return list(_LIVE)
