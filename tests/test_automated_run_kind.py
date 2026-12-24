"""Tests for automated run kind (zoroval.run.kind = 'automated')."""

import asyncio
import logging
import sys
import types

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

import zoroval
from zoroval._config import resolve
from zoroval._processor import ZorovalSpanProcessor
from zoroval._transport import Transport
from zoroval._util import reset_log_once
from zoroval.integrations import openai as openai_int

KEY = "zv_ingest_abcdefghijkl_" + "a" * 30


class _CollectExporter(SpanExporter):
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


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


@pytest.fixture
def start():
    reset_log_once()
    collector = _CollectExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(collector))
    assert zoroval.init(
        api_key=KEY,
        ingest_url="http://127.0.0.1:9",
        tracer_provider=provider,
        instrument=False,
    )
    yield collector
    zoroval.shutdown(0.5)
    reset_log_once()


def _install_fake_openai(monkeypatch):
    class Completions:
        def __init__(self):
            self._client = types.SimpleNamespace(base_url=None)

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

    for cls, mod_name in (
        (Completions, "openai.resources.chat.completions"),
        (AsyncCompletions, "openai.resources.chat.completions"),
        (Responses, "openai.resources.responses"),
        (AsyncResponses, "openai.resources.responses"),
    ):
        cls.__module__ = mod_name
        for attr_name in ("create", "parse"):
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

    for name, mod in (
        ("openai", openai_mod),
        ("openai.resources", openai_res),
        ("openai.resources.chat", openai_chat),
        ("openai.resources.chat.completions", openai_chat_comp),
        ("openai.resources.responses", openai_resp),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return Completions()


@pytest.mark.parametrize("raw_kind", ["automated", "scheduled", "test", "AUTOMATED", "Scheduled", "  TeSt  "])
def test_kind_values_normalize_to_automated_without_setting_test(start, raw_kind):
    with zoroval.conversation(f"conv-{raw_kind}", kind=raw_kind):
        with zoroval.turn(input="ping") as t:
            with zoroval.step("work") as s:
                pass
    for obs in (t, s):
        assert obs.span.attributes["zoroval.run.kind"] == "automated"
        assert "zoroval.test" not in obs.span.attributes


@pytest.mark.parametrize("raw_kind", ["automated", "scheduled", "TEST"])
def test_turn_and_trace_kind_parameter(start, raw_kind):
    with zoroval.turn("check", kind=raw_kind) as t:
        pass
    assert t.span.attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in t.span.attributes

    with zoroval.trace("nightly", kind=raw_kind) as tr:
        pass
    assert tr.span.attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in tr.span.attributes


def test_default_kind_none_emits_no_run_kind_attribute(start):
    with zoroval.conversation("normal-chat"):
        with zoroval.turn(input="hi") as t:
            with zoroval.step("reply") as s:
                pass
    with zoroval.trace("normal-job") as tr:
        pass
    for obs in (t, s, tr):
        assert "zoroval.run.kind" not in obs.span.attributes
        assert "zoroval.test" not in obs.span.attributes


@pytest.mark.parametrize("bad_kind", ["manual", "human", "prod", 123, True])
def test_unknown_kind_fails_open_and_logs_once(start, caplog, bad_kind):
    with caplog.at_level(logging.WARNING, logger="zoroval"):
        with zoroval.conversation("c-bad", kind=bad_kind):
            with zoroval.turn(input="hi") as t:
                pass
        with zoroval.turn(input="hi2", kind=bad_kind) as t2:
            pass
        with zoroval.trace("job", kind=bad_kind) as tr:
            pass
    for obs in (t, t2, tr):
        assert "zoroval.run.kind" not in obs.span.attributes
        assert "zoroval.test" not in obs.span.attributes
    warnings = [r for r in caplog.records if "unknown run kind" in r.getMessage()]
    assert len(warnings) == 1


def test_unknown_kind_does_not_clear_outer_automated_context(start):
    with zoroval.conversation("outer", kind="automated"):
        with zoroval.conversation("inner", kind="unknown"):
            with zoroval.turn(input="hi") as t:
                pass
    assert t.span.attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in t.span.attributes


def test_generation_span_propagates_run_kind(start, monkeypatch):
    completions = _install_fake_openai(monkeypatch)
    openai_int.instrument()
    try:
        with zoroval.conversation("auto-conv", kind="scheduled"):
            with zoroval.turn(input="hi"):
                completions.create(model="gpt-5-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        openai_int.uninstrument()

    gen_spans = [s for s in start.spans if (s.attributes or {}).get("zoroval.observation.type") == "generation"]
    assert len(gen_spans) == 1
    assert gen_spans[0].attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in gen_spans[0].attributes


def test_nesting_and_reset_behavior(start):
    with zoroval.conversation("c1"):
        with zoroval.turn(input="before") as before:
            pass
        with zoroval.turn(input="auto", kind="automated") as auto:
            with zoroval.step("child") as child:
                pass
            with zoroval.turn(input="nested", kind="test") as nested:
                pass
            with zoroval.step("after-nested") as after_nested:
                pass
        with zoroval.turn(input="after") as after:
            pass

    assert "zoroval.run.kind" not in before.span.attributes
    assert auto.span.attributes["zoroval.run.kind"] == "automated"
    assert child.span.attributes["zoroval.run.kind"] == "automated"
    assert nested.span.attributes["zoroval.run.kind"] == "automated"
    assert after_nested.span.attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.run.kind" not in after.span.attributes


def test_empty_conversation_id_with_kind_still_propagates(start):
    with zoroval.conversation("", kind="automated"):
        with zoroval.turn(input="hi") as t:
            pass
    assert t.span.attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in t.span.attributes


def test_automated_helper_context_and_decorator(start):
    with zoroval.automated():
        with zoroval.turn(input="sync-block") as t1:
            pass

    @zoroval.automated
    def sync_fn():
        with zoroval.turn(input="sync-dec") as obs:
            return obs

    @zoroval.automated("scheduled")
    async def async_fn():
        await asyncio.sleep(0)
        with zoroval.turn(input="async-dec") as obs:
            return obs

    t2 = sync_fn()
    t3 = asyncio.run(async_fn())

    with zoroval.turn(input="outside") as t4:
        pass

    for obs in (t1, t2, t3):
        assert obs.span.attributes["zoroval.run.kind"] == "automated"
        assert "zoroval.test" not in obs.span.attributes
    assert "zoroval.run.kind" not in t4.span.attributes


def test_async_contextvar_isolation(start):
    async def run_automated():
        with zoroval.conversation("auto-task", kind="automated"):
            await asyncio.sleep(0.01)
            with zoroval.turn(input="auto") as obs:
                await asyncio.sleep(0.01)
                return obs

    async def run_human():
        with zoroval.conversation("human-task"):
            await asyncio.sleep(0.01)
            with zoroval.turn(input="human") as obs:
                await asyncio.sleep(0.01)
                return obs

    async def main():
        return await asyncio.gather(run_automated(), run_human())

    auto_obs, human_obs = asyncio.run(main())
    assert auto_obs.span.attributes["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in auto_obs.span.attributes
    assert "zoroval.run.kind" not in human_obs.span.attributes


def test_processor_stamps_foreign_genai_span_with_run_kind():
    cfg = resolve(api_key=KEY, ingest_url="http://127.0.0.1:9")
    transport = Transport(cfg)
    processor = ZorovalSpanProcessor(cfg, transport)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    foreign_tracer = provider.get_tracer("opentelemetry.instrumentation.openai")

    with zoroval.conversation("foreign-auto", kind="automated"):
        with foreign_tracer.start_as_current_span("chat gpt-5-mini", attributes={"gen_ai.operation.name": "chat"}):
            pass

    with zoroval.conversation("foreign-human"):
        with foreign_tracer.start_as_current_span("chat gpt-5-mini", attributes={"gen_ai.operation.name": "chat"}):
            pass

    assert len(processor._queue) == 2
    auto_span, auto_extras, _, _ = processor._queue[0]
    human_span, human_extras, _, _ = processor._queue[1]
    assert auto_extras["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in auto_extras
    assert not human_extras or "zoroval.run.kind" not in human_extras

    raw = transport.encode_spans([auto_span, human_span], {auto_span.context.span_id: auto_extras})
    req = ExportTraceServiceRequest.FromString(raw)
    pb_spans = req.resource_spans[0].scope_spans[0].spans
    auto_attrs = {kv.key: kv.value.string_value for kv in pb_spans[0].attributes}
    human_attrs = {kv.key: kv.value.string_value for kv in pb_spans[1].attributes}
    assert auto_attrs["zoroval.run.kind"] == "automated"
    assert "zoroval.test" not in auto_attrs
    assert "zoroval.run.kind" not in human_attrs

    processor.shutdown(0.5)


def test_ignore_still_suppresses_inside_automated(start):
    with zoroval.conversation("auto-ignored", kind="automated"):
        with zoroval.ignore():
            with zoroval.turn(input="skip") as skipped:
                pass
    assert skipped.span is otel_trace.INVALID_SPAN
    assert start.spans == []
