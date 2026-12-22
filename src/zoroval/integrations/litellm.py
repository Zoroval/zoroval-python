"""LiteLLM keeps its conversation: `callbacks=["otel"]` makes LiteLLM's spans in its logging thread pool.
For a streamed call that work was handed over without the caller's context, so the span had no
`zoroval.conversation` id, and one chat split into several traces (found 2026-11-25). Each task in that
pool now runs in a copy of the caller's context (copied per task, never shared or taken from another
thread), without the caller's current OpenTelemetry span: with a parent span LiteLLM writes onto that
span instead of making its own, and by the time the pool runs it has usually ended, so the reply would
be lost. LiteLLM keeps making its own span, as before, now with the conversation.
"""

from __future__ import annotations

import contextvars
import sys
from typing import Any

from .._on_import import OnImport
from .._util import internal_error

MODULE = "litellm.litellm_core_utils.thread_pool_executor"
MARK = "__zoroval_context__"
_patched: list[Any] = []


def instrument() -> bool:
    """Patch LiteLLM's logging pool now if LiteLLM is loaded, or when it is imported. Never imports it."""
    module = sys.modules.get(MODULE)
    if module is None:
        _finder.add()
        return False
    return _patch(module)


def _patch(module: Any) -> bool:
    executor = getattr(module, "executor", None)
    submit = getattr(executor, "submit", None)
    if submit is None:
        return False
    if getattr(submit, MARK, False):
        return True

    def submit_in_context(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        if isinstance(getattr(fn, "__self__", None), contextvars.Context):
            return submit(fn, *args, **kwargs)  # LiteLLM copied the context itself
        try:
            ctx = contextvars.copy_context()
        except Exception as error:  # noqa: BLE001
            internal_error("litellm.copy_context", error)
            return submit(fn, *args, **kwargs)
        return submit(ctx.run, _without_current_span, fn, *args, **kwargs)

    setattr(submit_in_context, MARK, True)
    try:
        executor.submit = submit_in_context
    except Exception as error:  # noqa: BLE001
        internal_error("litellm.instrument", error)
        return False
    _patched.append(executor)
    return True


_finder = OnImport(MODULE, _patch)


def _without_current_span(fn: Any, *args: Any, **kwargs: Any) -> Any:
    from opentelemetry import context as otel_context
    token = otel_context.attach(otel_context.Context())
    try:
        return fn(*args, **kwargs)
    finally:
        otel_context.detach(token)


def uninstrument() -> None:
    _finder.remove()
    while _patched:
        executor = _patched.pop()
        try:
            if getattr(executor.__dict__.get("submit"), MARK, False):
                del executor.submit
        except Exception as error:  # noqa: BLE001
            internal_error("litellm.uninstrument", error)
