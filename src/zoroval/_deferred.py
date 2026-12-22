"""Content that is captured now and turned into JSON later, on the export thread.

A model call only pays for `snapshot()`: a copy of the containers (lists, dicts, SDK models) that
shares the text inside them, so its cost follows the number of messages, not their size. Building the
messages, redaction, JSON and the size cap run when the export thread picks the span up.

The raw values never become span attributes: they stay in a `Deferred` beside the span, and only the
finished text is put on the copy of the span that is sent.
"""

from __future__ import annotations

import copy
import datetime
import decimal
import enum
import re
import threading
import time
import uuid
from typing import Any, Callable, Optional

from ._util import internal_error

MAX_DEPTH = 100

# Values that cannot change: shared, not copied.
_FIXED = frozenset({int, float, bool, type(None), datetime.datetime, datetime.date, datetime.time,
                    datetime.timedelta, uuid.UUID, decimal.Decimal})
NOT_GIVEN_NAMES = frozenset({"NotGiven", "Omit", "_NotGiven", "_Omit"})   # the provider SDKs' "not set" objects


class CannotSnapshot(Exception):
    """A type this module does not know how to copy safely. The caller captures it at once instead."""


# What stands in for a long inline image, audio clip or file. The mappers turn it into their placeholder.
_MEDIA = "data:[omitted]"
_MIN_MEDIA = 256


_BASE64 = re.compile(r"(?:data:[^,]{0,200};base64,)?[A-Za-z0-9+/=_\-\r\n]{128}")


def _is_media(key: Any, value: str, holder: dict, parent: Any) -> bool:
    """Is this inline media, in one of the places where a provider request holds it? `holder` is the dict
    with `key`, and `parent` the key that dict sits under."""
    if key == "data":
        place = holder.get("type") == "base64" or parent == "input_audio"
    elif key == "file_data":
        place = parent == "file" or holder.get("type") == "input_file"
    elif key == "result":
        place = holder.get("type") == "image_generation_call"
    else:
        place = key in ("url", "image_url") and value.startswith("data:")
    return place and _BASE64.match(value) is not None


def _is_tool_input(key: Any, holder: dict) -> bool:
    """What the model gave a tool is the app's data, whatever its fields are called."""
    return key == "arguments" or (key == "input" and str(holder.get("type")).endswith("tool_use"))


def snapshot(value: Any, *, request: bool = False) -> tuple[Any, int]:
    """(a copy the app cannot change, about how many characters it holds). `request`: part of a provider
    request. Its inline media is never recorded, so it is left out and not kept in memory."""
    walk = _Walk(request)
    return walk.copy(value), walk.size


class _Walk:
    __slots__ = ("size", "request", "_path", "_models")

    def __init__(self, request: bool) -> None:
        self.size = 0
        self.request = request
        self._models = 0               # how many SDK models are around the current value
        self._path: set[int] = set()   # ids of the containers around the current value

    def copy(self, value: Any) -> Any:
        kind = type(value)
        if kind is str:
            self.size += len(value)
            return value
        if kind is dict:
            return self._dict(value, None)
        if kind is bytes:
            # Never sent: only the length is (see _json). A model may write its own bytes out as text.
            if not self._models:
                return f"[{len(value)} bytes omitted]"
            self.size += len(value)
            return value
        if kind in _FIXED:
            self.size += 8
            return value
        if kind is list:
            self._enter(value)
            out: Any = [self.copy(item) for item in value]
        elif kind is tuple:
            self._enter(value)
            out = tuple([self.copy(item) for item in value])
        elif isinstance(value, enum.Enum) or kind.__name__ in NOT_GIVEN_NAMES:
            return value
        elif hasattr(kind, "__pydantic_serializer__") and hasattr(kind, "__pydantic_fields_set__"):
            self._enter(value)
            self._models += 1
            out = _copy_model(value, kind, self)
            self._models -= 1
        else:
            raise CannotSnapshot(kind.__name__)
        self._path.discard(id(value))
        return out

    def _enter(self, holder: Any) -> None:
        path = self._path
        if id(holder) in path or len(path) > MAX_DEPTH:
            raise CannotSnapshot("holds itself, or is nested too deep")
        path.add(id(holder))

    def _dict(self, value: dict, parent: Any) -> dict:
        out = {}
        size, entered = 0, False
        for key, item in value.items():
            if type(key) is not str and type(key) not in _FIXED:
                raise CannotSnapshot(type(key).__name__)
            if type(item) is str:
                if self.request and len(item) >= _MIN_MEDIA and _is_media(key, item, value, parent):
                    item = _MEDIA
                size += len(item) + 8
                out[key] = item
            else:
                if not entered:   # most dicts hold only text: those need no loop check
                    self._enter(value)
                    entered = True
                if self.request and _is_tool_input(key, value):
                    self.request = False
                    try:
                        out[key] = self.copy(item)
                    finally:
                        self.request = True
                else:
                    out[key] = self._dict(item, key) if type(item) is dict else self.copy(item)
        if entered:
            self._path.discard(id(value))
        self.size += size
        return out


def _copy_model(value: Any, kind: type, walk: _Walk) -> Any:
    """What pydantic's own model copy does, with the field values copied too."""
    extra = getattr(value, "__pydantic_extra__", None)
    private = getattr(value, "__pydantic_private__", None)
    new = kind.__new__(kind)
    set_ = object.__setattr__
    set_(new, "__dict__", walk.copy(dict(value.__dict__)))
    set_(new, "__pydantic_extra__", None if extra is None else walk.copy(dict(extra)))
    set_(new, "__pydantic_fields_set__", set(value.__pydantic_fields_set__))
    set_(new, "__pydantic_private__", None if private is None else dict(private))
    return new


# ---------------------------------------------------------------------------- one span's content

class Deferred:
    """The content fields of one span, not processed yet."""

    __slots__ = ("_fields", "__weakref__")

    def __init__(self) -> None:
        self._fields: dict[str, tuple] = {}   # attribute key -> (value, capture, size)

    @property
    def size(self) -> int:
        return sum(field[2] for field in list(self._fields.values()))

    def add(self, key: str, value: Any, capture: Callable[[Any, Any], Any], cfg: Any, request: bool) -> bool:
        """Take a snapshot of `value` for attribute `key`. False: capture it now, it cannot be copied."""
        self._fields.pop(key, None)   # set twice: the last value wins
        try:
            value, size = snapshot(value, request=request)
        except Exception:  # noqa: BLE001  (unknown type, or changed by another thread meanwhile)
            return False
        self._fields[key] = (value, capture, min(size, cfg.max_content_bytes))
        return True

    def captured(self, cfg: Any) -> list[tuple[str, Any]]:
        """Process every field: (key, Captured) pairs. A field that fails is left out, never sent raw."""
        out = []
        for key, (value, capture, _) in list(self._fields.items()):
            try:
                out.append((key, capture(value, cfg)))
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
MAX_PAUSE_S = 0.01     # never longer: a flush or the process exit may be waiting
HANDOVER_S = 0.00005   # in a hurry: just long enough for a waiting thread to take over
# Some systems turn that into milliseconds (coarse timers, a throttled process). While a flush or the exit
# waits, the next slice is then longer, so that most of the time is still spent working. Python makes a busy
# thread give way after 5 ms anyway.
WORK_PER_PAUSE = 4
MAX_SLICE_S = 0.05


class _Pace(threading.local):
    hurry: Optional[Callable[[], int]] = None     # None: not the export thread
    since = 0.0
    pause = 0.0                                   # how long the last short break really took


_pace = _Pace()


RELAXED, HURRIED, AWAITED = 0, 1, 2


def set_pace(hurry: Callable[[], int]) -> None:
    """Called by the export thread. `hurry()`: RELAXED, HURRIED (the queue fills up: only short breaks) or
    AWAITED (a flush or the exit waits for this work)."""
    _pace.hurry = hurry
    _pace.since = time.perf_counter()


def start_slice() -> None:
    """The export thread begins to work: time it spent waiting or sending is not part of the slice."""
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
    level = hurry()
    if level == AWAITED and spent < min(_pace.pause * WORK_PER_PAUSE, MAX_SLICE_S):
        return
    begun = time.perf_counter()
    time.sleep(HANDOVER_S if level else min(spent, MAX_PAUSE_S))
    _pace.since = time.perf_counter()
    _pace.pause = _pace.since - begun if level else 0.0
