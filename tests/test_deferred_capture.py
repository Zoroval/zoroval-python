"""Content is processed on the export thread when only Zoroval reads the spans. What is sent must be what
the inline path sends, a frozen export thread must not hold a call, and no one may see raw content."""

import dataclasses
import json
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest
import zstandard
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import SpanLimits, SpanProcessor, TracerProvider

import zoroval
from zoroval import _deferred, _json, _setup, _state
from zoroval._transport import SendResult
from zoroval.integrations import anthropic as anthropic_integration
from zoroval.integrations import openai as openai_integration

KEY = "zv_ingest_abcdefghijkl_" + "x" * 30
SECRET = "priya@example.com"


class Seen(SpanProcessor):
    """The app's own exporter: keeps what each span holds when it ends."""

    def __init__(self):
        self.spans = {}

    def on_end(self, span):
        self.spans[span.name] = dict(span.attributes)


def _plain(value):
    kind = value.WhichOneof("value")
    return [_plain(v) for v in value.array_value.values] if kind == "array_value" else getattr(value, kind)


class App:
    def __init__(self, monkeypatch, own, processors=(), limits=None, **options):
        self.provider = TracerProvider(span_limits=limits)
        for processor in processors:
            self.provider.add_span_processor(processor)
        if own:
            monkeypatch.setattr(_setup, "_own_tracer_provider", self.provider)
        assert zoroval.init(api_key=KEY, ingest_url="http://127.0.0.1:9", tracer_provider=self.provider,
                            instrument=False, **options)
        self.bodies = []
        monkeypatch.setattr(_state.get().transport, "send", self._send)

    def _send(self, url, body, **kwargs):
        self.bodies.append(body)
        return SendResult(True, 200)

    def sent(self):
        """Attributes of every span on the wire, by span name."""
        assert zoroval.flush(5)
        out = {}
        for body in self.bodies:
            request = ExportTraceServiceRequest.FromString(zstandard.ZstdDecompressor().decompress(body))
            for rs in request.resource_spans:
                for ss in rs.scope_spans:
                    for span in ss.spans:
                        out[span.name] = {kv.key: _plain(kv.value) for kv in span.attributes}
        return out


@pytest.fixture
def app(monkeypatch):
    def start(own=True, **options):
        return App(monkeypatch, own, **options)
    yield start
    zoroval.shutdown(0.5)


CLIENT = SimpleNamespace(_client=SimpleNamespace(base_url=SimpleNamespace(host="api.openai.com", port=None)))
TOOLS = [{"type": "function", "function": {"name": "pay", "parameters": {"type": "object"}}}]


def chat_kwargs():
    return {"model": "m", "tools": TOOLS, "messages": [
        {"role": "system", "content": "Be kind."},
        {"role": "user", "content": [{"type": "text", "text": f"I am {SECRET} नमस्ते"},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c0", "function": {"name": "pay", "arguments": f'{{"to":"{SECRET}"}}'}}]},
        {"role": "tool", "tool_call_id": "c0", "content": [{"type": "text", "text": "paid " + "y" * 3000}]}]}


def chat_reply():
    return {"id": "r1", "model": "m-1", "usage": {"prompt_tokens": 3, "completion_tokens": 2}, "choices": [
        {"finish_reason": "tool_calls", "message": {"content": f"Mailing {SECRET}", "tool_calls": [
            {"id": "c1", "function": {"name": "pay", "arguments": f'{{"to":"{SECRET}"}}'}}]}}]}


def run_chat():
    with zoroval.conversation("chat-1"):
        with zoroval.turn("turn", input={"text": SECRET}, metadata={"mail": SECRET}) as turn:
            gen = openai_integration._chat_start(CLIENT, chat_kwargs())
            openai_integration._chat_finish(gen, chat_reply())
            turn.set_output(("done", SECRET))
    return gen


def run_claude():
    gen = anthropic_integration._start(CLIENT, {
        "model": "c", "system": f"Help {SECRET}", "tools": [{"name": "pay", "input_schema": {}}],
        "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": SECRET}]}]})
    anthropic_integration._finish(gen, {"id": "m1", "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "t1", "name": "pay", "input": {"to": SECRET, "n": 1.5}}]})
    return gen


def boom(value):
    raise RuntimeError("no")


@pytest.mark.parametrize("options", [
    {}, {"redact": "basic"}, {"redact": boom}, {"redact": ["basic", lambda v: v]},
    {"max_content_bytes": 900}, {"redact": "basic", "max_content_bytes": 900}, {"sample_rate": 0.0}],
    ids=["off", "basic", "raises", "basic+fn", "cut", "basic+cut", "sampled-out"])
def test_sends_what_the_inline_path_sends(app, options):
    results = []
    for own in (True, False):
        started = app(own=own, **options)
        gens = [run_chat(), run_claude()]
        assert bool(_state.get().processor._only_reader()) is own
        inline = not own or options.get("redact") not in (None, "basic")
        assert ("gen_ai.input.messages" in gens[0].span.attributes) is (inline and options.get("redact") is not boom)
        results.append(started.sent())
        for name, attrs in results[-1].items():
            assert name == "turn" or attrs.pop("zoroval.sdk.overhead_us") >= 0
        zoroval.shutdown(0.5)
    deferred, inline = results
    assert deferred == inline
    if options.get("sample_rate") == 0.0:
        assert not deferred
    elif options.get("redact"):
        assert deferred["chat m"]["zoroval.redacted"] is True
        assert SECRET not in json.dumps(deferred)


def test_the_app_can_change_its_messages_after_the_call(app):
    started = app()
    kwargs, reply = chat_kwargs(), chat_reply()
    gen = openai_integration._chat_start(CLIENT, kwargs)
    kwargs["messages"][0]["content"] = "changed"
    kwargs["messages"][1]["content"][0]["text"] = "changed"
    kwargs["messages"].clear()
    openai_integration._chat_finish(gen, reply)
    reply["choices"][0]["message"]["content"] = "changed"
    attrs = started.sent()["chat m"]
    messages = json.loads(attrs["gen_ai.input.messages"])
    assert len(messages) == 4 and "changed" not in json.dumps(attrs)


def test_a_frozen_export_thread_does_not_hold_the_call(app, monkeypatch):
    release = threading.Event()
    started = app()
    processor = _state.get().processor
    finish = processor._finish_content
    monkeypatch.setattr(processor, "_finish_content", lambda batch: release.wait(5) and finish(batch))
    run_chat()
    threading.Thread(target=zoroval.flush, args=(3,), daemon=True).start()   # wake the export thread now
    time.sleep(0.05)
    begin = time.monotonic()
    for _ in range(20):
        run_chat()
    assert time.monotonic() - begin < 1
    release.set()
    assert "gen_ai.output.messages" in started.sent()["chat m"]


def test_with_another_exporter_content_is_ready_and_clean_when_the_span_ends(app):
    seen = Seen()
    app(redact="basic", processors=[seen])
    run_chat()
    assert "[EMAIL]" in seen.spans["chat m"]["gen_ai.input.messages"]
    assert "[EMAIL]" in seen.spans["turn"]["zoroval.output"]
    assert SECRET not in json.dumps(seen.spans)


def test_an_exporter_that_joins_during_a_call_sees_clean_content(app):
    seen = Seen()
    started = app(redact="basic")
    gen = openai_integration._chat_start(CLIENT, chat_kwargs())
    assert SECRET not in json.dumps(dict(gen.span.attributes))
    started.provider.add_span_processor(seen)
    openai_integration._chat_finish(gen, chat_reply())
    assert "[EMAIL]" in seen.spans["chat m"]["gen_ai.input.messages"]
    assert SECRET not in json.dumps(seen.spans)
    assert started.sent()["chat m"]["gen_ai.input.messages"] == seen.spans["chat m"]["gen_ai.input.messages"]


def test_attribute_length_limit_of_the_app_is_kept(app):
    started = app(limits=SpanLimits(max_span_attribute_length=50))
    run_chat()
    assert len(started.sent()["chat m"]["gen_ai.input.messages"]) == 50


def test_other_tools_spans_are_redacted_on_a_copy(app):
    started = app(redact="basic")
    span = started.provider.get_tracer("openinference.instrumentation.x").start_span("theirs")
    span.set_attribute("input.value", SECRET)
    span.end()
    assert started.sent()["theirs"]["input.value"] == "[EMAIL]"
    assert span.attributes["input.value"] == SECRET


def test_a_span_that_cannot_be_cleaned_is_not_sent(app, monkeypatch):
    started = app(redact="basic")
    monkeypatch.setattr(_state.get().processor, "_scrub", boom)
    span = started.provider.get_tracer("openinference.instrumentation.x").start_span("theirs")
    span.set_attribute("input.value", SECRET)
    span.end()
    run_chat()
    assert set(started.sent()) == {"turn", "chat m"}


def test_tool_run_right_after_the_reply_is_linked(app):
    started = app()
    with zoroval.turn("turn"):
        gen = openai_integration._chat_start(CLIENT, chat_kwargs())
        openai_integration._chat_finish(gen, chat_reply())
        with zoroval.tool("pay", arguments={"to": SECRET}):
            pass
    assert started.sent()["execute_tool pay"]["gen_ai.tool.call.id"] == "c1"


def test_redact_function_runs_on_the_calling_thread(app):
    """It may read thread-local state. Run elsewhere it would see none, and could let raw text through."""
    local = threading.local()
    local.hide = True
    started = app(redact=lambda value: "[HIDDEN]" if getattr(local, "hide", False) else value)
    run_chat()
    span = started.provider.get_tracer("openinference.instrumentation.x").start_span("theirs")
    span.set_attribute("input.value", SECRET)
    span.end()
    spans = started.sent()
    assert len(spans) == 3 and SECRET not in json.dumps(spans)
    assert spans["theirs"]["input.value"] == "[HIDDEN]"


@pytest.mark.parametrize("slept", [30.0, 0.004])
def test_a_pause_is_short_however_long_the_thread_waited(monkeypatch, slept):
    pauses = []
    monkeypatch.setattr(_deferred.time, "sleep", pauses.append)
    monkeypatch.setattr(_deferred, "_pace", _deferred._Pace())
    _deferred.set_pace(lambda: False)
    _deferred._pace.since -= slept
    _deferred.breathe()
    assert len(pauses) == 1 and 0.004 <= pauses[0] <= _deferred.MAX_PAUSE_S


def test_first_trace_after_an_idle_time_is_sent_at_once(app):
    started = app(flush_interval=0.01)
    with zoroval.turn("one", input="x"):
        pass
    started.sent()
    time.sleep(1.5)
    with zoroval.turn("two", input="x"):
        pass
    time.sleep(0.4)
    assert len(started.bodies) == 2


def test_bytes_are_not_kept(app):
    started = app()
    with zoroval.turn("turn", input={"pdf": b"x" * 5_000_000}) as turn:
        ((value, _, size),) = turn.span._zoroval_deferred._fields.values()
        assert value == {"pdf": "[5000000 bytes omitted]"} and size < 1000
    assert started.sent()["turn"]["zoroval.input"] == '{"pdf":"[5000000 bytes omitted]"}'


class Client:
    """A provider client whose call takes 50 ms."""
    _client = CLIENT._client

    def create(self, **kwargs):
        time.sleep(0.05)
        return iter([{"choices": []}] * 3) if kwargs.get("stream") else chat_reply()


Client.create = openai_integration._wrap_sync(Client.create, openai_integration._chat_start, openai_integration._chat_finish,
                                              openai_integration._ChatStreamState, Client, "create")


def test_overhead_is_our_time_inside_the_call_only(app):
    def slow(value):
        time.sleep(0.02)
        return value

    def overhead(**options):
        started = app(**options)
        Client().create(**chat_kwargs())
        whole = started.sent()["chat m"]["zoroval.sdk.overhead_us"]
        started.bodies.clear()
        for _ in Client().create(**chat_kwargs(), stream=True):
            time.sleep(0.02)   # the app's time between chunks
        streamed = started.sent()["chat m"]["zoroval.sdk.overhead_us"]
        zoroval.shutdown(0.5)
        assert type(whole) is type(streamed) is int
        return whole, streamed

    assert all(0 < value < 20_000 for value in overhead())
    # Work that is still done during the call counts: here two input fields, then the output and the tool call.
    whole, streamed = overhead(redact=slow)
    assert whole >= 80_000 and streamed >= 40_000


def test_a_type_that_cannot_be_copied_is_captured_at_once(app):
    @dataclasses.dataclass
    class Order:
        id: int

    started = app()
    order = Order(1)
    with zoroval.turn("turn", input={"order": order}) as turn:
        order.id = 2
        turn.set_output("first")
        turn.set_output(order)     # the last value wins, whichever way each was captured
        order.id = 3
    attrs = started.sent()["turn"]
    assert (attrs["zoroval.input"], attrs["zoroval.output"]) == ('{"order":{"id":1}}', '{"id":2}')


def test_snapshot_of_a_pydantic_model():
    pydantic = pytest.importorskip("pydantic")

    class Part(pydantic.BaseModel):
        model_config = {"extra": "allow"}
        text: str
        tags: list = []

    part = Part(text="a", tags=[1], more={"k": [2]})
    copy, _ = _deferred.snapshot([part])
    before = _json.dumps([part])
    part.text, part.more["k"][0] = "b", 9
    part.tags.append(2)
    assert _json.dumps(copy) == before


@pytest.mark.parametrize("value", [object(), {1, 2}, iter([1]), {(1, 2): 3}])
def test_snapshot_refuses_what_it_does_not_know(value):
    with pytest.raises(_deferred.CannotSnapshot):
        _deferred.snapshot(value)


def test_snapshot_refuses_a_loop():
    loop = []
    loop.append(loop)
    with pytest.raises(_deferred.CannotSnapshot):
        _deferred.snapshot(loop)


def test_a_large_object_that_holds_itself_is_not_copied_a_hundred_times():
    loop = {"items": [{"id": i} for i in range(20_000)]}
    loop["self"] = loop
    begin = time.monotonic()
    with pytest.raises(_deferred.CannotSnapshot):
        _deferred.snapshot(loop)
    assert time.monotonic() - begin < 0.5


def test_the_same_object_twice_is_not_a_loop():
    part = {"text": "a"}
    assert _deferred.snapshot([part, part])[0] == [part, part]


def test_inline_media_is_not_kept_and_is_recorded_as_before(app):
    data = "A" * 3_000_000
    kept = 'see {"url": "data:image/png;base64,' + "B" * 400 + '"}'
    openai_kwargs = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": kept},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64," + data}}]}]}
    claude_kwargs = {"model": "c", "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]}]}
    results = []
    for own in (True, False):
        started = app(own=own, max_queue_bytes=100_000)
        before = zoroval.status()["spans_dropped"]
        openai_integration._chat_start(CLIENT, openai_kwargs).finish()
        anthropic_integration._start(CLIENT, claude_kwargs).finish()
        assert zoroval.status()["spans_dropped"] == before
        results.append(started.sent())
        zoroval.shutdown(0.5)
    for spans in results:
        for attrs in spans.values():
            del attrs["zoroval.sdk.overhead_us"]
    assert results[0] == results[1]
    parts = json.loads(results[0]["chat m"]["gen_ai.input.messages"])[0]["parts"]
    assert parts[0]["content"] == kept
    assert [p["content"] for p in parts[1:]] == ["[image omitted]", "[audio omitted]", "[file omitted]"]


ROWS = "name,total\n" + "ana,12\n" * 60
B64 = "QUJD" * 200
TOOL_INPUTS = [{"format": "csv", "data": ROWS}, {"file_data": ROWS}, {"type": "base64", "data": B64},
               {"input_audio": {"data": B64, "format": "wav"}}, {"file": {"file_data": B64}},
               {"url": "data:text/csv;base64," + B64}]


def test_tool_input_and_tool_results_are_not_taken_for_media(app):
    blocks = [{"type": "tool_use", "id": f"t{i}", "name": "save", "input": value} for i, value in enumerate(TOOL_INPUTS)]
    claude = {"model": "claude", "messages": [
        {"role": "assistant", "content": blocks},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": ROWS},
                                     {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": ROWS}]}]}]}
    chat = {"model": "chat", "messages": [
        {"role": "assistant", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "save", "arguments": arguments}}
            for i, value in enumerate(TOOL_INPUTS) for arguments in (json.dumps(value), value)]},
        {"role": "tool", "tool_call_id": "c0", "content": json.dumps({"format": "csv", "data": ROWS})}]}
    responses = {"model": "responses", "input": [
        {"type": "function_call", "call_id": "f", "name": "save", "arguments": json.dumps(TOOL_INPUTS[0])},
        {"type": "function_call_output", "call_id": "f", "output": json.dumps({"format": "csv", "data": ROWS})}]}
    results = []
    for own in (True, False):
        started = app(own=own)
        anthropic_integration._start(CLIENT, claude).finish()
        openai_integration._chat_start(CLIENT, chat).finish()
        openai_integration._responses_start(CLIENT, responses).finish()
        results.append({name: attrs["gen_ai.input.messages"] for name, attrs in started.sent().items()})
        zoroval.shutdown(0.5)
    assert results[0] == results[1]
    assert "omitted" not in str(results[0])
    counts = {name: (text.count("ana,12"), text.count(B64)) for name, text in results[0].items()}
    assert counts == {"chat claude": (240, 4), "chat chat": (300, 8), "chat responses": (120, 0)}


@pytest.mark.parametrize("own", [True, False], ids=["deferred", "inline"])
@pytest.mark.parametrize("redact", ["basic", lambda v: json.loads(json.dumps(v).replace(SECRET, "[EMAIL]"))],
                         ids=["basic", "function"])
def test_redaction_covers_errors_stop_sequences_and_metadata(app, own, redact):
    seen = Seen()
    started = app(own=own, redact=redact, processors=() if own else [seen])
    statuses = []
    with zoroval.turn("turn", metadata={"mail": SECRET}) as turn:
        gen = openai_integration._responses_start(CLIENT, {"model": "r", "input": "x", "stop": SECRET})
        openai_integration._responses_finish(gen, {"status": "failed", "error": {"message": f"bad {SECRET}"}, "output": []})
        statuses.append(gen.span.status.description)
        gen = openai_integration._chat_start(CLIENT, {"model": "m", "messages": [], "stop": [SECRET]})
        gen.fail(ValueError(f"no {SECRET}"))
        statuses += [gen.span.status.description, str(gen.span.events[0].attributes)]
        gen = anthropic_integration._start(CLIENT, {"model": "c", "messages": [], "stop_sequences": [SECRET]})
        state = openai_integration._ResponsesStreamState(gen)
        state.observe({"type": "error", "message": f"cut {SECRET}"})
        state.finish(None)
        statuses.append(gen.span.status.description)
        turn.set_error(f"failed for {SECRET}")
        statuses.append(turn.span.status.description)
    assert all("[EMAIL]" in text and SECRET not in text for text in statuses), statuses
    spans = started.sent()
    assert SECRET not in json.dumps(spans) and len(spans) == 4
    for name in ("chat r", "chat m", "chat c"):
        assert spans[name]["gen_ai.request.stop_sequences"] == ["[EMAIL]"]


def test_queue_limit_counts_content_that_is_still_raw(app):
    started = app(max_queue_bytes=300_000, max_batch_bytes=10_000_000)
    before = zoroval.status()["spans_dropped"]
    for i in range(5):
        with zoroval.turn(f"turn {i}", input="x" * 100_000):
            pass
    assert zoroval.status()["queue_bytes"] <= 300_000
    assert zoroval.status()["spans_dropped"] - before == 3
    assert set(started.sent()) == {"turn 3", "turn 4"}


def test_calls_that_end_together_start_one_export_thread(app, monkeypatch):
    app()
    processor = _state.get().processor
    started = []

    class SlowToStart(threading.Thread):
        def start(self):
            started.append(self)
            time.sleep(0.02)
            super().start()

    callers = [threading.Thread(target=processor._ensure_worker) for _ in range(8)]
    monkeypatch.setattr(threading, "Thread", SlowToStart)
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert len(started) == 1


# Plain init() in a process of its own, as an app calls it: Zoroval makes the global provider.
PLAIN_INIT = """
import json, zstandard, zoroval
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import SpanProcessor
from zoroval import _state
from zoroval._transport import SendResult

assert zoroval.init(api_key="zv_ingest_abcdefghijkl_" + "x" * 30, ingest_url="http://127.0.0.1:9", redact="basic")
state, bodies = _state.get(), []
state.transport.send = lambda url, body, **kw: bodies.append(body) or SendResult(True, 200)

def sent():
    assert zoroval.flush(5)
    out = []
    for body in bodies:
        for rs in ExportTraceServiceRequest.FromString(zstandard.ZstdDecompressor().decompress(body)).resource_spans:
            for ss in rs.scope_spans:
                out += [(s.name, {kv.key: kv.value.string_value for kv in s.attributes}) for s in ss.spans]
    bodies.clear()
    return out

class Theirs(SpanProcessor):
    def __init__(self):
        self.seen = []
    def on_end(self, span):
        self.seen.append(dict(span.attributes))

def join():
    theirs = Theirs()
    trace.get_tracer_provider().add_span_processor(theirs)
    return theirs
"""


def run_app(body):
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", PLAIN_INIT + textwrap.dedent(body)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_plain_init_defers_until_another_exporter_joins():
    run_app("""
        def turn():
            with zoroval.turn("t", input="mail a@b.co") as obs:
                pass
            return obs.span.attributes
        assert state.processor._only_reader()
        assert "zoroval.input" not in turn()
        assert sent()[0][1]["zoroval.input"] == '"mail [EMAIL]"'
        theirs = join()
        assert not state.processor._only_reader()
        turn()
        assert theirs.seen[0]["zoroval.input"] == sent()[0][1]["zoroval.input"] == '"mail [EMAIL]"'
    """)


def test_openai_client_with_plain_init():
    pytest.importorskip("openai")
    run_app("""
        import openai
        try:
            import httpx2 as httpx
        except ImportError:
            import httpx
        def handler(request):
            choice = {"index": 0, "finish_reason": "stop"}
            if json.loads(request.content).get("stream"):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                         "choices": [{**choice, "delta": {"content": "to a@b.co"}}]}
                return httpx.Response(200, content=f"data: {json.dumps(chunk)}\\n\\ndata: [DONE]\\n\\n".encode(),
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"id": "c", "object": "chat.completion", "created": 1, "model": "m",
                                             "choices": [{**choice, "message": {"role": "assistant", "content": "to a@b.co"}}]})
        client = openai.OpenAI(api_key="k", base_url="http://f.test/v1",
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        def calls():
            history = [{"role": "user", "content": "I am a@b.co"}]
            reply = client.chat.completions.create(model="m", messages=history).choices[0].message
            history.append(reply)
            for _ in client.chat.completions.create(model="m", messages=history, stream=True):
                pass
            reply.content = "changed"
        calls()
        deferred = sent()
        assert len(deferred) == 2 and state.processor._only_reader()
        assert len(json.loads(deferred[1][1]["gen_ai.input.messages"])) == 2
        for _, attrs in deferred:
            assert "a@b.co" not in json.dumps(attrs) and "changed" not in json.dumps(attrs)
            assert "to [EMAIL]" in attrs["gen_ai.output.messages"]
        theirs = join()
        calls()
        keys = ("gen_ai.input.messages", "gen_ai.output.messages")
        assert [[a[k] for k in keys] for a in theirs.seen] == [[a[k] for k in keys] for _, a in deferred]
        assert zoroval.status()["internal_errors"] == 0
    """)


def test_every_span_lost_at_shutdown_is_counted_and_logged_once(app, monkeypatch, caplog):
    app()
    finish = _deferred.Deferred.finish
    busy = threading.Event()

    def slow(self, span, cfg):
        busy.set()
        time.sleep(0.4)
        return finish(self, span, cfg)

    monkeypatch.setattr(_deferred.Deferred, "finish", slow)
    before = zoroval.status()
    for _ in range(3):
        with zoroval.turn("t", input="x"):
            pass
    threading.Thread(target=zoroval.flush, args=(0.1,), daemon=True).start()
    assert busy.wait(5)     # one span is being processed, in no queue
    worker = _state.get().processor._thread
    zoroval.shutdown(0.1)
    worker.join(5)          # it ends after shutdown gave up, and must not be counted again
    after = zoroval.status()
    assert {k: after[k] - before[k] for k in ("spans_queued", "spans_exported", "spans_failed", "spans_dropped")} == {
        "spans_queued": 3, "spans_exported": 0, "spans_failed": 3, "spans_dropped": 0}
    lines = [record.getMessage() for record in caplog.records if "not sent" in record.getMessage()]
    assert len(lines) == 1 and "3 span(s)" in lines[0] and "zoroval.flush(60)" in lines[0]


def test_flush_before_exit_sends_a_batch_jobs_large_prompts(app, monkeypatch):
    monkeypatch.setattr(_deferred, "HANDOVER_S", _deferred.SLICE_S)   # a slow machine: idle at least half the time
    started = app(redact="basic")
    before = zoroval.status()
    text = "the order of priya@example.com is 4521, sent on 12 May; " * 18_000
    for i in range(40):
        openai_integration._chat_start(CLIENT, {"model": "m", "messages": [{"role": "user", "content": f"{i} {text}"}]}).finish()
    assert zoroval.flush(60)
    after = zoroval.shutdown()
    assert after["spans_exported"] - before["spans_exported"] == 40
    assert after["spans_dropped"] == before["spans_dropped"] and after["spans_failed"] == before["spans_failed"]
    assert started.bodies


def test_a_flush_spends_its_time_working_where_short_breaks_take_long(monkeypatch):
    clock = [100.0]
    slept = []

    def sleep(seconds):
        slept.append(0.004)
        clock[0] += 0.004

    monkeypatch.setattr(_deferred, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(_deferred, "_pace", _deferred._Pace())
    _deferred.set_pace(lambda: _deferred.AWAITED)
    for _ in range(10_000):
        clock[0] += 0.0001   # one second of work
        _deferred.breathe()
    assert 0.1 < sum(slept) < 0.3
