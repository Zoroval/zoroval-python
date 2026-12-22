"""init() never imports a provider package for the app, and still records calls when the app imports it later."""

import os
import subprocess
import sys

import pytest

KEY = "zv_ingest_abcdefghijkl_" + "x" * 30
STUBS = {
    "openai/__init__.py": "",
    "openai/resources/__init__.py": "",
    "openai/resources/chat/__init__.py": "",
    "openai/resources/chat/completions.py":
        "class Completions:\n    def create(self): return 'reply'\nclass AsyncCompletions(Completions): pass\n",
    "anthropic/__init__.py": "",
    "anthropic/resources/__init__.py": "",
    "anthropic/resources/messages.py":
        "class Messages:\n    def create(self): return 'reply'\nclass AsyncMessages(Messages): pass\n",
}
PRELUDE = f"""
import sys, zoroval
from zoroval._on_import import OnImport
from zoroval.integrations._common import is_ours
def init(**kw): assert zoroval.init(api_key="{KEY}", ingest_url="http://127.0.0.1:9", **kw)
def waiting(): return sorted(f.name for f in sys.meta_path if isinstance(f, OnImport) and "." not in f.name)
def seen(): return zoroval.status()["instrumented"]
"""


@pytest.fixture
def run(tmp_path):
    for name, source in STUBS.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)

    def go(code):
        path = os.pathsep.join([str(tmp_path), *filter(None, [os.environ.get("PYTHONPATH")])])
        done = subprocess.run([sys.executable, "-c", PRELUDE + code + "\nzoroval.shutdown(0.2); print('OK')"],
                              env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, timeout=60)
        assert done.stdout.strip() == "OK", done.stderr
    return go


def test_init_imports_no_provider(run):
    run("""
init()
assert not {"openai", "anthropic", "litellm"} & set(sys.modules)
assert seen() == {"openai": False, "anthropic": False, "litellm": False} and waiting() == ["anthropic", "openai"]
""")


def test_a_provider_imported_after_init_is_wrapped_and_the_other_stays_out(run):
    run("""
init()
from openai.resources.chat.completions import Completions
assert is_ours(Completions.__dict__["create"]) and seen()["openai"] is True
assert "anthropic" not in sys.modules and waiting() == ["anthropic"]
from anthropic.resources.messages import Messages
assert is_ours(Messages.__dict__["create"]) and seen()["anthropic"] is True and waiting() == []
""")


def test_a_provider_imported_before_init_is_wrapped_at_once(run):
    run("""
import anthropic
init()
from anthropic.resources.messages import Messages
assert is_ours(Messages.__dict__["create"]) and seen()["anthropic"] is True and waiting() == ["openai"]
""")


def test_only_the_named_provider_is_wrapped(run):
    run("""
init(instrument=["anthropic"])
from openai.resources.chat.completions import Completions
assert not is_ours(Completions.__dict__["create"]) and waiting() == ["anthropic"]
""")


def test_after_shutdown_an_import_is_left_alone(run):
    run("""
init()
zoroval.shutdown(0.2)
from openai.resources.chat.completions import Completions
assert waiting() == [] and not is_ours(Completions.__dict__["create"])
init()
assert is_ours(Completions.__dict__["create"])
""")


def test_a_missing_or_broken_provider_fails_as_it_would_without_zoroval(run):
    run("""
import os, pathlib
init()
broken = pathlib.Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) / "anthropic" / "__init__.py"
broken.write_text("raise RuntimeError('broken install')")
for _ in range(2):
    try: import anthropic
    except RuntimeError as error: assert str(error) == "broken install"
    else: raise SystemExit("no error")
broken.write_text("fixed = True  # now it loads")
import importlib; importlib.invalidate_caches()
from anthropic.resources.messages import Messages
assert is_ours(Messages.__dict__["create"])
""")
