"""init(), shutdown(), flush() and status(): provider setup and coexistence.

Coexistence (design section 3, PoC section 5):
- If an OpenTelemetry SDK TracerProvider is already global (the app's own, Langfuse's,
  OpenInference's), Zoroval adds its processor to it and creates no provider.
- If none is global, Zoroval creates one and makes it global, so instrumentations that start later
  (Langfuse creates its provider only when none is set) share it.
- If the app sets its own provider after Zoroval did, OpenTelemetry refuses the second one. Zoroval
  then moves the app's span processors onto the global provider, so the app's exporters keep
  receiving spans (other install order).
- Zoroval exports only GenAI spans; the app's HTTP and database spans never leave through us.
"""

from __future__ import annotations

import atexit
import os
import threading
from typing import Any, Callable, Optional, Sequence

from opentelemetry import trace as otel_trace

from . import _config, _context, _state
from ._processor import ZorovalSpanProcessor
from ._transport import Transport
from ._util import COUNTERS, internal_error, log_once, logger
from ._version import SCOPE_NAME, __version__

_LOCK = threading.Lock()
_hook_installed = False
_original_set_provider: Optional[Callable[..., Any]] = None
_atexit_registered = False
_own_tracer_provider: Any = None   # the provider Zoroval created, if it did


def _sdk_provider_class() -> Any:
    from opentelemetry.sdk.trace import TracerProvider
    return TracerProvider


def _install_set_provider_hook() -> None:
    """Bridge a provider the app sets after us onto the global one (second install order)."""
    global _hook_installed, _original_set_provider
    if _hook_installed:
        return
    import opentelemetry.trace as trace_module

    original = trace_module._set_tracer_provider
    _original_set_provider = original

    def _set_tracer_provider(tracer_provider: Any, log: bool) -> None:
        state = _state.get()
        current = trace_module._TRACER_PROVIDER
        if (state is not None and state.owns_provider and current is state.provider
                and tracer_provider is not state.provider
                and isinstance(tracer_provider, _sdk_provider_class())):
            try:
                theirs = tracer_provider._active_span_processor
                state.provider.add_span_processor(theirs)
                logger.info("zoroval: an app TracerProvider was set after zoroval.init(); its span processors "
                            "were attached to the global provider so both receive spans.")
                return
            except Exception as error:  # noqa: BLE001
                internal_error("bridge_provider", error)
        original(tracer_provider, log)

    trace_module._set_tracer_provider = _set_tracer_provider
    _hook_installed = True


def _remove_set_provider_hook() -> None:
    global _hook_installed, _original_set_provider
    if not _hook_installed or _original_set_provider is None:
        return
    import opentelemetry.trace as trace_module
    trace_module._set_tracer_provider = _original_set_provider
    _hook_installed = False
    _original_set_provider = None


_log_hook_installed = False
_original_set_logger_provider: Optional[Callable[..., Any]] = None
_own_logger_provider: Any = None


def _own_logs_provider(cfg: _config.Config) -> Any:
    """No SDK LoggerProvider is global: make one and set it, so instrumentors that put content in log
    events (OTel contrib botocore, google-genai) have somewhere to emit. None if someone else won."""
    global _own_logger_provider
    from opentelemetry.sdk.resources import Resource

    from ._otel_logs import LoggerProvider, get_logger_provider, set_logger_provider
    attrs = {"service.name": cfg.service_name}
    if cfg.environment:
        attrs["deployment.environment.name"] = cfg.environment
    provider = LoggerProvider(resource=Resource.create(attrs))
    set_logger_provider(provider)
    if get_logger_provider() is not provider:
        current = get_logger_provider()
        return current if isinstance(current, LoggerProvider) else None
    _own_logger_provider = provider
    _install_set_logger_provider_hook()
    return provider


def _install_set_logger_provider_hook() -> None:
    """OpenTelemetry sets the global LoggerProvider once. An app that sets its own after zoroval.init()
    would be refused and its log exporters would get nothing, so their processors move onto ours."""
    global _log_hook_installed, _original_set_logger_provider
    if _log_hook_installed:
        return
    try:
        from ._otel_logs import LoggerProvider
        from ._otel_logs import api_internal as logs_module
        original = logs_module._set_logger_provider
    except (ImportError, AttributeError) as error:
        internal_error("logger_provider_hook", error)
        return

    def _set_logger_provider(logger_provider: Any, log: bool) -> None:
        current = getattr(logs_module, "_LOGGER_PROVIDER", None)
        if (_own_logger_provider is not None and current is _own_logger_provider
                and logger_provider is not current and isinstance(logger_provider, LoggerProvider)):
            try:
                current.add_log_record_processor(logger_provider._multi_log_record_processor)
                logger.info("zoroval: an app LoggerProvider was set after zoroval.init(); its log processors "
                            "were attached to the global provider so both receive log records.")
                return
            except Exception as error:  # noqa: BLE001
                internal_error("bridge_logger_provider", error)
        original(logger_provider, log)

    logs_module._set_logger_provider = _set_logger_provider
    _original_set_logger_provider = original
    _log_hook_installed = True


def _remove_set_logger_provider_hook() -> None:
    global _log_hook_installed, _original_set_logger_provider
    if not _log_hook_installed or _original_set_logger_provider is None:
        return
    from ._otel_logs import api_internal as logs_module
    logs_module._set_logger_provider = _original_set_logger_provider
    _log_hook_installed = False
    _original_set_logger_provider = None


def _attach_logs(cfg: _config.Config, transport: Transport) -> Any:
    """The OTel contrib instrumentors put message content in GenAI log events. Export those events
    (and only those) to /v1/logs, through the app's SDK LoggerProvider or one we create."""
    try:
        from ._otel_logs import (BatchLogRecordProcessor, LoggerProvider, LogRecordExporter, LogRecordExportResult,
                                 get_logger_provider)
    except ImportError:
        return None
    provider = get_logger_provider()
    if not isinstance(provider, LoggerProvider):
        provider = _own_logs_provider(cfg)
        if provider is None:
            return None
    elif provider is _own_logger_provider:
        _install_set_logger_provider_hook()  # init() again after shutdown()

    import time

    class _ZorovalLogExporter(LogRecordExporter):  # type: ignore[misc]
        def export(self, batch: Sequence[Any]) -> Any:
            try:
                if not cfg.api_key:
                    return LogRecordExportResult.FAILURE
                body = transport.compress(transport.encode_logs(batch))
                result = transport.send(cfg.logs_url, body, deadline=time.monotonic() + 30, kind="logs")
                if result.ok:
                    COUNTERS.add("logs_exported", len(batch) - result.rejected)
                    return LogRecordExportResult.SUCCESS
                COUNTERS.add("logs_failed", len(batch))
            except Exception as error:  # noqa: BLE001
                internal_error("log_export", error)
            return LogRecordExportResult.FAILURE

        def shutdown(self) -> None:
            pass

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return True

    # Before OpenTelemetry 1.35 the method is named `emit`.
    queue_record = getattr(BatchLogRecordProcessor, "on_emit", None) or BatchLogRecordProcessor.emit

    class _GenAIOnly(BatchLogRecordProcessor):  # type: ignore[misc]
        def on_emit(self, log_data: Any) -> None:
            try:
                if _context.is_ignored():
                    return
                record = getattr(log_data, "log_record", log_data)
                name = getattr(record, "event_name", None) or (getattr(record, "attributes", None) or {}).get(
                    "event.name") or ""
                if str(name).startswith("gen_ai."):
                    queue_record(self, log_data)
            except Exception as error:  # noqa: BLE001
                internal_error("log_emit", error)

        emit = on_emit

    processor = _GenAIOnly(_ZorovalLogExporter(), schedule_delay_millis=1000)
    provider.add_log_record_processor(processor)
    return processor


def init(api_key: Optional[str] = None, *, ingest_url: Optional[str] = None, service_name: Optional[str] = None,
         environment: Optional[str] = None, release: Optional[str] = None,
         redact: Any = None, hash_user_id: Optional[bool] = None, user_id_salt: Optional[str] = None,
         sample_rate: Optional[float] = None, capture_ungrouped: Optional[bool] = None,
         instrument: Any = True, tracer_provider: Any = None, enabled: Optional[bool] = None,
         **options: Any) -> bool:
    """Start Zoroval tracing. Safe to call more than once; never raises.

    api_key: defaults to the ZOROVAL_INGEST_KEY environment variable.
    instrument: True (OpenAI and Anthropic when installed), False, or a list such as ["openai"].
    redact: off by default. "basic" replaces card numbers, emails, phone numbers, Aadhaar, PAN and
    API keys with labels; a function(value) -> value runs your own; ["basic", fn] runs both, basic first.
    hash_user_id: off by default. When True, hashes user IDs locally with HMAC-SHA256 before export.
    user_id_salt: optional stable salt for hash_user_id (env: ZOROVAL_USER_ID_SALT). Defaults to
    "zoroval:user_id:v1" and is never derived from ZOROVAL_INGEST_KEY.
    sample_rate: head sampling, 0.0 to 1.0, kept whole per conversation (or per trace).
    capture_ungrouped: True by default (env: ZOROVAL_CAPTURE_UNGROUPED). When False, generation calls
    with no conversation(), parent span, inherited conversation/session id, or previous_response_id are skipped.
    Returns True when tracing is active.
    """
    try:
        return _init(api_key=api_key, ingest_url=ingest_url, service_name=service_name, environment=environment,
                     release=release, redact=redact, hash_user_id=hash_user_id, user_id_salt=user_id_salt,
                     sample_rate=sample_rate, capture_ungrouped=capture_ungrouped,
                     instrument=instrument, tracer_provider=tracer_provider, enabled=enabled, **options)
    except TypeError:
        raise  # a wrong argument name is a coding error the developer must see
    except Exception as error:  # noqa: BLE001
        internal_error("init", error)
        return False


def _init(*, instrument: Any, tracer_provider: Any, **kwargs: Any) -> bool:
    global _atexit_registered, _own_tracer_provider
    with _LOCK:
        if _state.get() is not None:
            log_once("init-twice", "zoroval: init() was already called; the first configuration stays.")
            return True
        cfg = _config.resolve(**kwargs)
        if not cfg.enabled:
            return False
        if not cfg.api_key:
            log_once("no-key", "zoroval: no ingest key (set ZOROVAL_INGEST_KEY or run `zoroval login`). "
                     "Tracing is off.")
            return False
        if _config.key_id_of(cfg.api_key) is None:
            log_once("bad-key", "zoroval: ZOROVAL_INGEST_KEY does not look like a Zoroval ingest key "
                     "(zv_ingest_...). Tracing is off. Run `zoroval doctor`.")
            return False

        if cfg.legacy_capture_content is False:
            # Content-off was removed in 0.3.0. Starting anyway would send what this app chose not to.
            log_once("capture-content-removed", "zoroval: capture_content (or ZOROVAL_CAPTURE_CONTENT) was "
                     "removed in 0.3.0. Tracing is off so prompts and outputs are not sent. Remove it, and use "
                     "zoroval.init(redact=...) to clean content before it is sent.")
            return False
        if cfg.legacy_capture_content:
            log_once("capture-content-true", "zoroval: capture_content was removed in 0.3.0 and has no effect; "
                     "content is sent by default. You can remove it.")

        if not _config.ingest_url_ok(cfg.ingest_url):
            log_once("bad-url", "zoroval: the ingest URL must be https (http only for localhost). "
                     "Tracing is off so the key is not sent in clear text.")
            return False

        TracerProvider = _sdk_provider_class()
        provider = tracer_provider
        if provider is None:
            current = otel_trace.get_tracer_provider()
            if isinstance(current, TracerProvider):
                provider = current
        owns = provider is None
        if owns:
            from opentelemetry.sdk.resources import Resource
            attrs = {"service.name": cfg.service_name}
            if cfg.environment:
                attrs["deployment.environment.name"] = cfg.environment
            provider = TracerProvider(resource=Resource.create(attrs))
            otel_trace.set_tracer_provider(provider)
            if otel_trace.get_tracer_provider() is not provider:
                # Someone else won the race (or OTEL_PYTHON_TRACER_PROVIDER is set): attach to theirs.
                current = otel_trace.get_tracer_provider()
                if isinstance(current, TracerProvider):
                    provider, owns = current, False

        transport = Transport(cfg)
        if owns:
            _own_tracer_provider = provider
        processor = ZorovalSpanProcessor(cfg, transport, skip_content_when_sampled_out=owns)
        if provider is _own_tracer_provider:   # also on init() after shutdown()
            processor.own_provider = provider
        provider.add_span_processor(processor)
        tracer = provider.get_tracer(SCOPE_NAME, __version__)
        state = _state.State(cfg=cfg, tracer=tracer, provider=provider, owns_provider=owns,
                             processor=processor, transport=transport, pid=os.getpid())
        _state.set_state(state)
        if owns:
            _install_set_provider_hook()
        # Log events hold raw content and cannot be redacted here, so they stay off when redact is set.
        if cfg.export_logs and cfg.redact is None:
            state.log_processor = _attach_logs(cfg, transport)
        _instrument(state, instrument)
        if not _atexit_registered:
            atexit.register(_atexit)
            _atexit_registered = True
        logger.debug("zoroval: tracing on (key id %s, provider %s)", _config.key_id_of(cfg.api_key),
                     "own" if owns else "existing")
        return True


def _instrument(state: _state.State, instrument: Any) -> None:
    if instrument is False or instrument is None:
        return
    names = ("openai", "anthropic", "litellm") if instrument is True else tuple(instrument)
    for name in names:
        try:
            if name == "openai":
                from .integrations import openai as module
            elif name == "anthropic":
                from .integrations import anthropic as module  # type: ignore[no-redef]
            elif name == "litellm":
                from .integrations import litellm as module  # type: ignore[no-redef]
            else:
                log_once(f"unknown-integration:{name}", "zoroval: unknown integration %r ignored.", name)
                continue
            state.instrumented[name] = module.instrument()
        except Exception as error:  # noqa: BLE001
            internal_error(f"instrument.{name}", error)


def instrument_openai() -> bool:
    from .integrations import openai as module
    return module.instrument()


def instrument_anthropic() -> bool:
    from .integrations import anthropic as module
    return module.instrument()


def flush(timeout: float = 5.0) -> bool:
    """Send everything queued so far. For serverless handlers and scripts. Never raises."""
    state = _state.get()
    if state is None:
        return True
    ok = state.processor.flush(timeout)
    if state.log_processor is not None:
        try:
            state.log_processor.force_flush(int(max(timeout, 0) * 1000))
        except Exception as error:  # noqa: BLE001
            internal_error("log_flush", error)
    return ok


def shutdown(timeout: Optional[float] = None) -> dict[str, Any]:
    """Flush and stop, within `timeout` seconds (default 5). Returns status(). Never raises."""
    state = _state.get()
    if state is None:
        return status()
    try:
        state.processor.shutdown(timeout)
        if state.log_processor is not None:
            # Logs get one try each: no waiting out a pause, a backoff or retry sleeps at exit.
            state.transport.abort.set()
            try:
                state.log_processor.shutdown()
            except Exception as error:  # noqa: BLE001
                internal_error("log_shutdown", error)
        from .integrations import anthropic as anthropic_module
        from .integrations import openai as openai_module
        from .integrations import litellm as litellm_module
        openai_module.uninstrument()
        anthropic_module.uninstrument()
        litellm_module.uninstrument()
        if state.owns_provider:
            _remove_set_provider_hook()
        _remove_set_logger_provider_hook()
    except Exception as error:  # noqa: BLE001
        internal_error("shutdown", error)
    result = status()
    _state.set_state(None)
    from ._context import PENDING
    PENDING.clear()
    return result


def _atexit() -> None:
    state = _state.get()
    if state is not None and state.pid == os.getpid():
        shutdown()


def status() -> dict[str, Any]:
    """Counters and health: sent, dropped, failed, queue size, last error. Never shows the key."""
    state = _state.get()
    out: dict[str, Any] = {"active": state is not None}
    out.update(COUNTERS.as_dict())
    if state is not None:
        out.update(state.processor.queue_state())
        out["key_id"] = _config.key_id_of(state.cfg.api_key)
        out["ingest_url"] = state.cfg.ingest_url
        out["provider"] = "own" if state.owns_provider else "existing"
        out["instrumented"] = dict(state.instrumented)
        out["last_error"] = state.transport.last_error
        out["key_refused"] = state.transport.fatal_reason
        out["export_state"] = state.transport.export_state()
        out["export_resumes_in_s"] = round(state.transport.hold_remaining(), 1)
        out["sample_rate"] = state.cfg.sample_rate
        out["capture_ungrouped"] = state.cfg.capture_ungrouped
        out["redact"] = state.cfg.redact_mode
        out["hash_user_id"] = state.cfg.hash_user_id
    return out
