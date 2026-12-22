"""Content that is captured now and turned into JSON later, on the export thread.

A model call only pays for `snapshot()`: a copy of the containers (lists, dicts, SDK models) that
shares the text inside them, so its cost follows the number of messages, not their size. Building the
messages, redaction, JSON and the size cap run when the export thread picks the span up.

The raw values never become span attributes: they stay in a `Deferred` beside the span, and only the
finished text is put on the copy of the span that is sent.
"""

from __future__ import annotations

import contextvars
import copy
import datetime
import decimal
import enum
import threading
import time
import uuid
from typing import Any, Callable, Optional

from ._util import internal_error

MAX_DEPTH = 100

# Values that cannot change: shared, not copied.
_FIXED = frozenset({int, float, bool, type(None), bytes, datetime.datetime, datetime.date, datetime.time,
                    datetime.timedelta, uuid.UUID, decimal.Decimal})
NOT_GIVEN_NAMES = frozenset({"NotGiven", "Omit", "_NotGiven", "_Omit"})   # the provider SDKs' "not set" objects


class CannotSnapshot(Exception):
    """A type this module does not know how to copy safely. The caller captures it at once instead."""


def snapshot(value: Any) -> tuple[Any, int]:
    """(a copy the app cannot change, about how many characters it holds)."""
    size = [0]
    return _copy(value, size, 0), size[0]


def _copy(value: Any, size: list[int], depth: int) -> Any:
    kind = type(value)
    if kind is str:
        size[0] += len(value)
        return value
    if kind in _FIXED:
        size[0] += 8
        return value
    if depth > MAX_DEPTH:
        raise CannotSnapshot("nested too deep")
    if kind is dict:
        out = {}
        for key, item in value.items():
            if type(key) is not str and type(key) not in _FIXED:
                raise CannotSnapshot(type(key).__name__)
            if type(item) is str:
                size[0] += len(item) + 8
                out[key] = item
            else:
                out[key] = _copy(item, size, depth + 1)
        return out
    if kind is list:
        return [_copy(item, size, depth + 1) for item in value]
    if kind is tuple:
        return tuple([_copy(item, size, depth + 1) for item in value])
    if isinstance(value, enum.Enum) or kind.__name__ in NOT_GIVEN_NAMES:
        return value
    if hasattr(kind, "__pydantic_serializer__") and hasattr(kind, "__pydantic_fields_set__"):
        return _copy_model(value, kind, size, depth)
    raise CannotSnapshot(kind.__name__)


def _copy_model(value: Any, kind: type, size: list[int], depth: int) -> Any:
    """What pydantic's own model copy does, with the field values copied too."""
    extra = getattr(value, "__pydantic_extra__", None)
    private = getattr(value, "__pydantic_private__", None)
    new = kind.__new__(kind)
    set_ = object.__setattr__
    set_(new, "__dict__", _copy(dict(value.__dict__), size, depth + 1))
    set_(new, "__pydantic_extra__", None if extra is None else _copy(dict(extra), size, depth + 1))
    set_(new, "__pydantic_fields_set__", set(value.__pydantic_fields_set__))
    set_(new, "__pydantic_private__", None if private is None else dict(private))
    return new


# ---------------------------------------------------------------------------- one span's content

class Deferred:
    """The content fields of one span, not processed yet."""

    __slots__ = ("_fields", "__weakref__")

    def __init__(self) -> None:
        self._fields: dict[str, tuple] = {}   # attribute key -> (value, capture, context, size)

    @property
    def size(self) -> int:
        return sum(field[3] for field in list(self._fields.values()))

    def add(self, key: str, value: Any, capture: Callable[[Any, Any], Any], cfg: Any) -> bool:
        """Take a snapshot of `value` for attribute `key`. False: capture it now, it cannot be copied."""
        self._fields.pop(key, None)   # set twice: the last value wins
        try:
            value, size = snapshot(value)
        except Exception:  # noqa: BLE001  (unknown type, or changed by another thread meanwhile)
            return False
        # The developer's redact function may read context variables (request, tenant) of the call.
        context = contextvars.copy_context() if cfg.redact is not None and cfg.redact_mode != "basic" else None
        self._fields[key] = (value, capture, context, min(size, cfg.max_content_bytes))
        return True

    def captured(self, cfg: Any) -> list[tuple[str, Any]]:
        """Process every field: (key, Captured) pairs. A field that fails is left out, never sent raw."""
        out = []
        for key, (value, capture, context, _) in list(self._fields.items()):
            try:
                out.append((key, context.run(capture, value, cfg) if context else capture(value, cfg)))
            except Exception as error:  # noqa: BLE001
                internal_error("deferred.capture", error)
            breathe()
        return out

    def finish(self, span: Any, cfg: Any) -> Any:
        """A copy of the ended `span` with the finished content."""
        from ._context import merge_captured
        attrs = dict(span.attributes or {})
        for key, captured in self.captured(cfg):
            merge_captured(attrs, key, captured)
        done = copy.copy(span)
        done._attributes = attrs
        return done


# ---------------------------------------------------------------------------- sharing the interpreter

# Python runs one thread at a time. A thread that wants to run waits up to 5 ms for a busy one, each time
# it comes back from the network, so the export thread works in short slices and sleeps in between.
SLICE_S = 0.0005
HANDOVER_S = 0.00005   # in a hurry: just long enough for a waiting thread to take over


class _Pace(threading.local):
    hurry: Optional[Callable[[], bool]] = None    # None: not the export thread
    since = 0.0


_pace = _Pace()


def set_pace(hurry: Callable[[], bool]) -> None:
    """Called by the export thread. `hurry()` is True when finishing soon matters more (a flush)."""
    _pace.hurry = hurry
    _pace.since = time.perf_counter()


def paced() -> bool:
    return _pace.hurry is not None


def breathe() -> None:
    """Let other threads run, when this is the export thread and its slice is used up."""
    hurry = _pace.hurry
    if hurry is None:
        return
    spent = time.perf_counter() - _pace.since
    if spent < SLICE_S:
        return
    time.sleep(HANDOVER_S if hurry() else spent)
    _pace.since = time.perf_counter()
