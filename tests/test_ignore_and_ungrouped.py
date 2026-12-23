"""Tests for zoroval.ignore(), OTel suppress_instrumentation, capture_ungrouped=False, and doctor spans."""

import asyncio
import json
import logging
import sys
import types

import pytest
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

import zoroval
from zoroval._config import resolve
from zoroval._util import COUNTERS, reset_log_once
from zoroval.cli.doctor import _test_spans
from zoroval.integrations import anthropic as anthropic_int
from zoroval.integrations import openai as openai_int

KEY = "zv_ingest_abcdefghijkl_" + "a" * 30


class _CollectExporter(SpanExporter):
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


class _DummyResource:
    def __init__(self, name="OpenAI"):
        self._client = type(name, (), {"base_url": None})()


class _FakeMessage:
    def __init__(self, content="ok"):
        self.role = "assistant"
        self.content = content


class _FakeChoice:
    def __init__(self, content="ok"):
        self.index = 0
        self.message = _FakeMessage(content)
        self.finish_reason = "stop"


class _FakeChatResponse:
    def __init__(self, content="ok"):
        self.id = "chatcmpl_1"
        self.model = "gpt-5-mini"
        self.choices = [_FakeChoice(content)]
        self.usage = None


class _FakeAnthropicResponse:
    def __init__(self, text="ok"):
        self.id = "msg_1"
        self.model = "claude-sonnet-4-5"
        self.content = [{"type": "text", "text": text}]
        self.stop_reason = "end_turn"
        self.usage = None


class _FakeStreamManager:
    def __init__(self):
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True
        return False

    async def __aenter__(self):
        self.entered = True
        return self

    async def __aexit__(self, *exc):
        self.exited = True
        return False


def _install_fake_providers(monkeypatch):
    class Completions:
        def create(self, *args, **kwargs):
            return _FakeChatResponse()

        def parse(self, *args, **kwargs):
            return _FakeChatResponse()

    class AsyncCompletions:
        async def create(self, *args, **kwargs):
            return _FakeChatResponse()

        async def parse(self, *args, **kwargs):
            return _FakeChatResponse()

    class Responses:
        def create(self, *args, **kwargs):
            return types.SimpleNamespace(id="resp_1", model="gpt-5", status="completed", output=[], usage=None)

        def parse(self, *args, **kwargs):
            return types.SimpleNamespace(id="resp_1", model="gpt-5", status="completed", output=[], usage=None)

    class AsyncResponses:
        async def create(self, *args, **kwargs):
            return types.SimpleNamespace(id="resp_1", model="gpt-5", status="completed", output=[], usage=None)

        async def parse(self, *args, **kwargs):
            return types.SimpleNamespace(id="resp_1", model="gpt-5", status="completed", output=[], usage=None)

    class Messages:
        def create(self, *args, **kwargs):
            return _FakeAnthropicResponse()

        def parse(self, *args, **kwargs):
            return _FakeAnthropicResponse()

        def stream(self, *args, **kwargs):
            return _FakeStreamManager()

    class AsyncMessages:
        async def create(self, *args, **kwargs):
            return _FakeAnthropicResponse()

        async def parse(self, *args, **kwargs):
            return _FakeAnthropicResponse()

        def stream(self, *args, **kwargs):
            return _FakeStreamManager()

    for cls, mod_name in (
        (Completions, "openai.resources.chat.completions"),
        (AsyncCompletions, "openai.resources.chat.completions"),
        (Responses, "openai.resources.responses"),
        (AsyncResponses, "openai.resources.responses"),
        (Messages, "anthropic.resources.messages"),
        (AsyncMessages, "anthropic.resources.messages"),
    ):
        cls.__module__ = mod_name
        for attr_name in ("create", "parse", "stream"):
            fn = cls.__dict__.get(attr_name)
            if fn is not None:
                fn.__module__ = mod_name

    openai_mod = types.ModuleType("openai")
    openai_res = types.ModuleType("openai.resources")
    openai_chat = types.ModuleType("openai.resources.chat")
    openai_chat_comp = types.ModuleType("openai.resources.chat.completions")
    openai_chat_comp.Completions = Completions
    openai_chat_comp.AsyncCompletions = AsyncCompletions
    openai_resp = types.ModuleType("openai.resources.responses")
    openai_resp.Responses = Responses
    openai_resp.AsyncResponses = AsyncResponses

    anth_mod = types.ModuleType("anthropic")
    anth_res = types.ModuleType("anthropic.resources")
    anth_msg = types.ModuleType("anthropic.resources.messages")
    anth_msg.Messages = Messages
    anth_msg.AsyncMessages = AsyncMessages

    for name, mod in (
        ("openai", openai_mod),
        ("openai.resources", openai_res),
        ("openai.resources.chat", openai_chat),
        ("openai.resources.chat.completions", openai_chat_comp),
        ("openai.resources.responses", openai_resp),
        ("anthropic", anth_mod),
        ("anthropic.resources", anth_res),
        ("anthropic.resources.messages", anth_msg),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return types.SimpleNamespace(
        Completions=Completions,
        AsyncCompletions=AsyncCompletions,
        Responses=Responses,
        AsyncResponses=AsyncResponses,
        Messages=Messages,
        AsyncMessages=AsyncMessages,
    )


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.delenv("ZOROVAL_CAPTURE_UNGROUPED", raising=False)
    monkeypatch.delenv("ZOROVAL_CAPTURE_CONTENT", raising=False)
    reset_log_once()
    collector = _CollectExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(collector))

    def _start(**options):
        ok = zoroval.init(
            api_key=KEY,
            ingest_url="http://127.0.0.1:9",
            tracer_provider=provider,
            instrument=False,
            **options,
        )
        assert ok
        return collector, provider

    yield _start
    zoroval.shutdown(0.5)
    openai_int.uninstrument()
    anthropic_int.uninstrument()
    reset_log_once()


def test_ignore_exported():
    assert "ignore" in zoroval.__all__
    assert hasattr(zoroval, "ignore")


def test_sync_ignore_context_and_decorator(sdk, monkeypatch):
    providers = _install_fake_providers(monkeypatch)
    collector, _ = sdk()
    assert openai_int.instrument()
    assert anthropic_int.instrument()

    oai = providers.Completions()
    anth = providers.Messages()

    with zoroval.conversation("chat-1", user_id="u1"):
        with zoroval.turn(input="user question") as t:
            with zoroval.ignore():
                oai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "title"}])
                anth.create(model="claude-sonnet-4-5", messages=[{"role": "user", "content": "route"}])
                with anth.stream(model="claude-sonnet-4-5", messages=[]) as mgr:
                    assert mgr.entered
                with zoroval.step("ignored-step") as s:
                    assert s.kind == "noop"
                with zoroval.tool("ignored-tool") as tl:
                    assert tl.kind == "noop"
                with zoroval.trace("ignored-trace") as tr:
                    assert tr.kind == "noop"

            @zoroval.ignore
            def make_title():
                oai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "make title"}])
                return "Title"

            @zoroval.ignore()
            def classify():
                anth.create(model="claude-sonnet-4-5", messages=[{"role": "user", "content": "classify"}])
                return {"intent": "billing"}

            assert make_title() == "Title"
            assert classify() == {"intent": "billing"}

            # Real call outside ignore inside the same turn is still captured.
            oai.create(model="gpt-5", messages=[{"role": "user", "content": "user question"}])
            t.set_output("answer")

    names = [s.name for s in collector.spans]
    assert "chat gpt-5" in names
    assert "turn" in names
    assert "chat gpt-5-mini" not in names
    assert "chat claude-sonnet-4-5" not in names
    assert "ignored-step" not in names
    assert "execute_tool ignored-tool" not in names
    assert "ignored-trace" not in names


def test_async_ignore_context_decorator_and_create_task(sdk, monkeypatch):
    providers = _install_fake_providers(monkeypatch)
    collector, _ = sdk()
    assert openai_int.instrument()
    assert anthropic_int.instrument()

    aoai = providers.AsyncCompletions()
    aanth = providers.AsyncMessages()

    async def scenario():
        with zoroval.conversation("chat-async", user_id="u2"):
            with zoroval.turn(input="hello") as t:
                async with zoroval.ignore():
                    await aoai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "bg"}])
                    await aanth.create(model="claude-sonnet-4-5", messages=[{"role": "user", "content": "bg"}])
                    async with aanth.stream(model="claude-sonnet-4-5", messages=[]) as mgr:
                        assert mgr.entered

                @zoroval.ignore
                async def bg_title():
                    await aoai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "title"}])
                    return "t"

                task = asyncio.create_task(bg_title())
                await task

                # Task created directly inside ignore() inherits the ContextVar even after block exits.
                async def raw_bg():
                    await asyncio.sleep(0)
                    await aoai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "raw"}])

                with zoroval.ignore():
                    raw_task = asyncio.create_task(raw_bg())
                await raw_task

                # Exception inside decorated helper restores ignore ContextVar cleanly.
                @zoroval.ignore
                async def failing_helper():
                    await aoai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "fail"}])
                    raise RuntimeError("boom")

                with pytest.raises(RuntimeError, match="boom"):
                    await failing_helper()

                await aoai.create(model="gpt-5", messages=[{"role": "user", "content": "real"}])
                t.set_output("real answer")

    asyncio.run(scenario())

    names = [s.name for s in collector.spans]
    assert "chat gpt-5" in names
    assert "turn" in names
    assert "chat gpt-5-mini" not in names
    assert "chat claude-sonnet-4-5" not in names


def test_ignore_prevents_response_chain_mutation(sdk, monkeypatch):
    providers = _install_fake_providers(monkeypatch)
    collector, _ = sdk()
    assert openai_int.instrument()

    resp_client = providers.Responses()
    with zoroval.turn(input="hi"):
        with zoroval.ignore():
            resp_client.create(model="gpt-5", input="bg", previous_response_id="resp_bg")

    turns = [s for s in collector.spans if s.name == "turn"]
    assert len(turns) == 1
    assert turns[0].attributes["zoroval.grouping"] == "ungrouped"


def test_stream_manager_created_outside_entered_inside_ignore(sdk, monkeypatch):
    providers = _install_fake_providers(monkeypatch)
    collector, _ = sdk()
    assert anthropic_int.instrument()

    anth = providers.Messages()
    mgr = anth.stream(model="claude-sonnet-4-5", messages=[{"role": "user", "content": "bg"}])
    with zoroval.ignore():
        with mgr as entered:
            assert entered.entered
    assert not any(s.name == "chat claude-sonnet-4-5" for s in collector.spans)


def test_otel_suppress_instrumentation_key(sdk, monkeypatch):
    providers = _install_fake_providers(monkeypatch)
    collector, provider = sdk()
    assert openai_int.instrument()
    assert anthropic_int.instrument()

    suppress_key = otel_context._SUPPRESS_INSTRUMENTATION_KEY
    oai = providers.Completions()
    anth = providers.Messages()
    state = zoroval._state.get()
    assert state is not None
    before_filtered = COUNTERS.spans_filtered

    queued = []
    orig_enqueue = state.processor._enqueue
    state.processor._enqueue = lambda span, extras, size, work=None: queued.append(span)

    tracer = provider.get_tracer("other.lib")
    try:
        with zoroval.conversation("chat-suppressed", user_id="u3"):
            token = otel_context.attach(otel_context.set_value(suppress_key, True))
            try:
                oai.create(model="gpt-5-mini", messages=[{"role": "user", "content": "secret"}])
                anth.create(model="claude-sonnet-4-5", messages=[{"role": "user", "content": "secret"}])
                # Direct Generation.__init__ also checks _SUPPRESS_INSTRUMENTATION_KEY.
                gen = openai_int._chat_start(_DummyResource(), {"model": "gpt-5-mini", "messages": []})
                assert not gen.active
                # Foreign GenAI span started inside suppress context and ended outside it is dropped.
                foreign_span = tracer.start_span(
                    "chat foreign",
                    attributes={"gen_ai.operation.name": "chat"},
                )
            finally:
                otel_context.detach(token)
            foreign_span.end()

            # Span started outside and ended inside suppress context is also dropped.
            late_span = tracer.start_span(
                "chat late",
                attributes={"gen_ai.operation.name": "chat"},
            )
            token2 = otel_context.attach(otel_context.set_value(suppress_key, True))
            try:
                late_span.end()
            finally:
                otel_context.detach(token2)

            # Unsuppressed call succeeds normally.
            oai.create(model="gpt-5", messages=[{"role": "user", "content": "visible"}])
    finally:
        state.processor._enqueue = orig_enqueue

    assert [s.name for s in queued] == ["chat gpt-5"]
    assert COUNTERS.spans_filtered >= before_filtered + 2


def test_capture_ungrouped_config_and_env(monkeypatch):
    monkeypatch.delenv("ZOROVAL_CAPTURE_UNGROUPED", raising=False)
    assert resolve(api_key=KEY).capture_ungrouped is True

    for falsy in ("0", "false", "FALSE", "no", "NO", "off", " off "):
        monkeypatch.setenv("ZOROVAL_CAPTURE_UNGROUPED", falsy)
        assert resolve(api_key=KEY).capture_ungrouped is False

    for truthy in ("1", "true", "yes", "on", "", "   "):
        monkeypatch.setenv("ZOROVAL_CAPTURE_UNGROUPED", truthy)
        assert resolve(api_key=KEY).capture_ungrouped is True

    monkeypatch.setenv("ZOROVAL_CAPTURE_UNGROUPED", "false")
    assert resolve(api_key=KEY, capture_ungrouped=True).capture_ungrouped is True
    monkeypatch.setenv("ZOROVAL_CAPTURE_UNGROUPED", "true")
    assert resolve(api_key=KEY, capture_ungrouped=False).capture_ungrouped is False


def test_capture_ungrouped_default_true_captures_bare_call(sdk, monkeypatch):
    providers = _install_fake_providers(monkeypatch)
    collector, _ = sdk()
    assert openai_int.instrument()
    assert zoroval.status()["capture_ungrouped"] is True

    before = COUNTERS.skipped_ungrouped
    providers.Completions().create(model="gpt-5", messages=[{"role": "user", "content": "bare"}])
    assert COUNTERS.skipped_ungrouped == before
    assert any(s.name == "chat gpt-5" for s in collector.spans)


def test_capture_ungrouped_false_behavior(sdk, monkeypatch, caplog):
    providers = _install_fake_providers(monkeypatch)
    collector, provider = sdk(capture_ungrouped=False)
    assert openai_int.instrument()
    assert zoroval.status()["capture_ungrouped"] is False

    oai = providers.Completions()
    resp_client = providers.Responses()
    before_skipped = COUNTERS.skipped_ungrouped

    with caplog.at_level(logging.WARNING, logger="zoroval"):
        # 1. Bare ungrouped call -> skipped, counter incremented, warning logged once.
        oai.create(model="gpt-5-bare-1", messages=[{"role": "user", "content": "bg1"}])
        oai.create(model="gpt-5-bare-2", messages=[{"role": "user", "content": "bg2"}])
        assert COUNTERS.skipped_ungrouped == before_skipped + 2
        assert zoroval.status()["skipped_ungrouped"] == before_skipped + 2
        warn_msgs = [r.message for r in caplog.records if "capture_ungrouped" in r.message]
        assert len(warn_msgs) == 1

        # 2. Active conversation() -> kept.
        with zoroval.conversation("chat-kept"):
            oai.create(model="gpt-5-conv", messages=[{"role": "user", "content": "hi"}])

        # 3. Active turn() -> kept.
        with zoroval.turn(input="hi"):
            oai.create(model="gpt-5-turn", messages=[{"role": "user", "content": "hi"}])

        # 4. Active trace() (not_chat) -> both trace root and generation kept.
        with zoroval.trace("nightly-job"):
            oai.create(model="gpt-5-trace", messages=[{"role": "user", "content": "job"}])

        # 5. Active step() and tool() -> kept.
        with zoroval.step("plan"):
            oai.create(model="gpt-5-step", messages=[])
        with zoroval.tool("lookup"):
            oai.create(model="gpt-5-tool", messages=[])

        # 6. Foreign parent span -> kept.
        foreign_tracer = provider.get_tracer("app.http")
        with foreign_tracer.start_as_current_span("POST /chat"):
            oai.create(model="gpt-5-parent", messages=[])

        # 7. Inherited session.id on parent span -> kept.
        with foreign_tracer.start_as_current_span("req", attributes={"session.id": "sess-1"}):
            oai.create(model="gpt-5-session", messages=[])

        # 8. OpenAI Responses API conversation id -> kept.
        resp_client.create(model="gpt-5-resp-conv", input="hi", conversation="conv_123")

        # 9. OpenAI Responses API previous_response_id -> kept (never drop Responses API chains).
        resp_client.create(model="gpt-5-resp-chain", input="follow up", previous_response_id="resp_prev")

    names = [s.name for s in collector.spans]
    assert "chat gpt-5-bare-1" not in names
    assert "chat gpt-5-bare-2" not in names
    for expected in (
        "chat gpt-5-conv",
        "chat gpt-5-turn",
        "nightly-job",
        "chat gpt-5-trace",
        "chat gpt-5-step",
        "chat gpt-5-tool",
        "chat gpt-5-parent",
        "chat gpt-5-session",
        "chat gpt-5-resp-conv",
        "chat gpt-5-resp-chain",
    ):
        assert expected in names

    trace_spans = [s for s in collector.spans if s.name == "nightly-job"]
    assert len(trace_spans) == 1
    assert trace_spans[0].attributes["zoroval.grouping"] == "not_chat"

    # Also verify foreign_llm_span_active does NOT increment skipped_ungrouped in Generation.__init__,
    # while the bare foreign generation span itself is dropped on end by the processor.
    skipped_now = COUNTERS.skipped_ungrouped
    with foreign_tracer.start_as_current_span("foreign llm", attributes={"gen_ai.operation.name": "chat"}):
        gen = openai_int._chat_start(_DummyResource(), {"model": "gpt-5-foreign", "messages": []})
        assert not gen.active
        assert COUNTERS.skipped_ungrouped == skipped_now
    assert COUNTERS.skipped_ungrouped == skipped_now + 1


def test_processor_drops_bare_foreign_generation_when_strict(sdk):
    _, provider = sdk(capture_ungrouped=False)
    state = zoroval._state.get()
    assert state is not None

    queued = []
    orig_enqueue = state.processor._enqueue
    state.processor._enqueue = lambda span, extras, size, work=None: queued.append(span)

    before_skipped = COUNTERS.skipped_ungrouped
    tracer = provider.get_tracer("third_party.llm")
    try:
        with tracer.start_as_current_span("bare foreign", attributes={"gen_ai.operation.name": "chat"}):
            pass
        with tracer.start_as_current_span(
            "chained foreign",
            attributes={"gen_ai.operation.name": "chat", "gen_ai.openai.previous_response_id": "resp_1"},
        ):
            pass
        with tracer.start_as_current_span(
            "session foreign",
            attributes={"gen_ai.operation.name": "chat", "session.id": "s1"},
        ):
            pass
        with tracer.start_as_current_span("parent"):
            with tracer.start_as_current_span("child foreign", attributes={"gen_ai.operation.name": "chat"}):
                pass
        with tracer.start_as_current_span(
            "trace root",
            attributes={"zoroval.observation.type": "trace", "zoroval.grouping": "not_chat"},
        ):
            pass
    finally:
        state.processor._enqueue = orig_enqueue

    assert [s.name for s in queued] == ["chained foreign", "session foreign", "child foreign", "trace root"]
    assert COUNTERS.skipped_ungrouped == before_skipped + 1


def test_doctor_spans_have_output_and_test_flag_on_turn_and_step():
    spans, conversation = _test_spans("zoroval-doctor")
    assert conversation.startswith("zoroval-doctor-")
    turns = [s for s in spans if s.attributes.get("zoroval.observation.type") == "turn"]
    steps = [s for s in spans if s.attributes.get("zoroval.observation.type") == "step"]
    assert len(turns) == 2
    assert len(steps) == 2

    for turn in turns:
        assert turn.attributes.get("zoroval.test") is True
        raw_out = turn.attributes.get("zoroval.output")
        assert isinstance(raw_out, str) and len(raw_out) > 0
        parsed = json.loads(raw_out)
        assert isinstance(parsed, str) and len(parsed) > 0

    for step in steps:
        assert step.attributes.get("zoroval.test") is True
