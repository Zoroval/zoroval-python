"""Run something when the app imports a module, without importing it for the app.

Provider packages are large: `anthropic` alone is over 3,000 modules. Loading one that the app never uses costs
it start-up time and memory, and makes every full garbage collection slower.
"""

from __future__ import annotations

import sys
from typing import Any, Callable

from ._util import internal_error


class OnImport:
    """A finder for one module only: `then(module)` runs once, as soon as the module has run. Every other
    import is left to the other finders."""

    def __init__(self, name: str, then: Callable[[Any], Any]) -> None:
        self.name = name
        self.then = then

    def add(self) -> None:
        if self not in sys.meta_path:
            sys.meta_path.insert(0, self)

    def remove(self) -> None:
        while self in sys.meta_path:
            sys.meta_path.remove(self)

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != self.name:
            return None
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                        spec.loader = _Loader(spec.loader, self)
                    return spec
        except Exception as error:  # noqa: BLE001
            internal_error("on_import.find_spec", error)
        return None


class _Loader:
    def __init__(self, loader: Any, watch: OnImport) -> None:
        self._loader = loader
        self._watch = watch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)

    def create_module(self, spec: Any) -> Any:
        return self._loader.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self._loader.exec_module(module)
        try:
            if self._watch in sys.meta_path:   # not after shutdown()
                self._watch.remove()
                self._watch.then(module)
        except Exception as error:  # noqa: BLE001
            internal_error("on_import.then", error)
