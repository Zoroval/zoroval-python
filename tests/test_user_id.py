"""Opt-in user_id capture, local HMAC-SHA256 hashing, env vars, provider fallbacks, and detect hints."""

import hashlib
import hmac

import pytest
from opentelemetry.sdk.trace import TracerProvider

import zoroval
from zoroval._config import DEFAULT_USER_ID_SALT, format_user_id, resolve
from zoroval.cli.detect import scan
from zoroval.integrations import anthropic as anthropic_int
from zoroval.integrations import openai as openai_int

KEY_A = "zv_ingest_abcdefghijkl_" + "a" * 30
KEY_B = "zv_ingest_mnopqrstuvwx_" + "b" * 30


@pytest.fixture
def start(monkeypatch):
    monkeypatch.delenv("ZOROVAL_HASH_USER_ID", raising=False)
    monkeypatch.delenv("ZOROVAL_USER_ID_SALT", raising=False)
    monkeypatch.delenv("ZOROVAL_CAPTURE_CONTENT", raising=False)

    def _start(api_key=KEY_A, **options):
        return zoroval.init(
            api_key=api_key,
            ingest_url="http://127.0.0.1:9",
            tracer_provider=TracerProvider(),
            instrument=False,
            **options,
        )

    yield _start
    zoroval.shutdown(0.5)


def test_golden_vectors():
    assert format_user_id("alice@example.com", hash_user_id=True, salt="zoroval:user_id:v1") == "u_e20667920c3736fb"
    assert format_user_id("alice@example.com", hash_user_id=True, salt="my-app-salt") == "u_a51ab34cc9ea5781"
    assert format_user_id("  alice@example.com  ", hash_user_id=True, salt="zoroval:user_id:v1") == "u_e20667920c3736fb"
    assert format_user_id("alice@example.com", hash_user_id=True, salt=None) == "u_e20667920c3736fb"
    assert DEFAULT_USER_ID_SALT == "zoroval:user_id:v1"


def test_empty_and_whitespace_return_none():
    for raw in (None, "", "   ", "\t\n"):
        assert format_user_id(raw, hash_user_id=False) is None
        assert format_user_id(raw, hash_user_id=True) is None


def test_already_hashed_id_is_idempotent():
    hashed = "u_e20667920c3736fb"
    assert format_user_id(hashed, hash_user_id=True, salt="zoroval:user_id:v1") == hashed
    assert format_user_id(hashed, hash_user_id=True, salt="other-salt") == hashed
    assert format_user_id(f"  {hashed}  ", hash_user_id=True, salt="other-salt") == hashed
    # Uppercase or wrong length is not considered already hashed.
    for not_hashed in ("u_E20667920C3736FB", "u_e20667920c3736f", "u_e20667920c3736fb0"):
        got = format_user_id(not_hashed, hash_user_id=True, salt="zoroval:user_id:v1")
        assert got != not_hashed
        assert got.startswith("u_") and len(got) == 18


def test_default_is_off_and_sends_raw_trimmed_id(start):
    assert start()
    assert zoroval.status()["hash_user_id"] is False
    with zoroval.conversation("c1", user_id="  alice@example.com  "):
        with zoroval.turn(input="hi") as obs:
            pass
    assert obs.span.attributes["zoroval.user.id"] == "alice@example.com"
    assert obs.span.attributes["user.id"] == "alice@example.com"


def test_opt_in_hashes_across_explicit_apis(start):
    assert start(hash_user_id=True)
    assert zoroval.status()["hash_user_id"] is True
    assert "user_id_salt" not in zoroval.status()

    expected = "u_e20667920c3736fb"

    with zoroval.conversation("c1", user_id="alice@example.com"):
        with zoroval.turn(input="hi") as obs:
            pass
    assert obs.span.attributes["zoroval.user.id"] == expected
    assert obs.span.attributes["user.id"] == expected

    with zoroval.turn(input="hi", user_id="  alice@example.com  ") as obs2:
        pass
    assert obs2.span.attributes["zoroval.user.id"] == expected

    with zoroval.trace("job", user_id="alice@example.com") as obs3:
        pass
    assert obs3.span.attributes["zoroval.user.id"] == expected

    with zoroval.turn(input="hi") as obs4:
        zoroval.set_user("alice@example.com")
    assert obs4.span.attributes["zoroval.user.id"] == expected

    with zoroval.turn(input="hi") as obs5:
        obs5.update(user_id="alice@example.com")
    assert obs5.span.attributes["zoroval.user.id"] == expected

    with zoroval.conversation("c2"):
        zoroval.set_user("alice@example.com")
        with zoroval.turn(input="hi") as obs6:
            pass
    assert obs6.span.attributes["zoroval.user.id"] == expected

    # Already-hashed value passes through unchanged.
    with zoroval.turn(input="hi", user_id=expected) as obs7:
        pass
    assert obs7.span.attributes["zoroval.user.id"] == expected


def test_conversation_created_before_init_still_hashes(start):
    conv = zoroval.conversation("c-pre", user_id="alice@example.com")
    assert start(hash_user_id=True)
    with conv:
        with zoroval.turn(input="hi") as obs:
            pass
    assert obs.span.attributes["zoroval.user.id"] == "u_e20667920c3736fb"


def test_whitespace_user_id_sets_no_attribute(start):
    assert start(hash_user_id=True)
    with zoroval.conversation("c1", user_id="   "):
        with zoroval.turn(input="hi") as obs:
            obs.set_user("   ")
    assert "zoroval.user.id" not in obs.span.attributes
    assert "user.id" not in obs.span.attributes


def test_salt_never_derived_from_ingest_key():
    cfg_a = resolve(api_key=KEY_A, hash_user_id=True)
    cfg_b = resolve(api_key=KEY_B, hash_user_id=True)
    assert cfg_a.user_id_salt is None
    assert cfg_b.user_id_salt is None
    assert format_user_id("alice@example.com", hash_user_id=True, salt=cfg_a.user_id_salt) == "u_e20667920c3736fb"
    assert format_user_id("alice@example.com", hash_user_id=True, salt=cfg_b.user_id_salt) == "u_e20667920c3736fb"


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "True", "yes", "YES", "on", " ON "])
def test_env_hash_user_id_truthy(monkeypatch, raw):
    monkeypatch.setenv("ZOROVAL_HASH_USER_ID", raw)
    assert resolve(api_key=KEY_A).hash_user_id is True


@pytest.mark.parametrize("raw", ["0", "false", "FALSE", "no", "off", "", "   ", "maybe", "2"])
def test_env_hash_user_id_falsy_or_unknown(monkeypatch, raw):
    monkeypatch.setenv("ZOROVAL_HASH_USER_ID", raw)
    assert resolve(api_key=KEY_A).hash_user_id is False


def test_env_salt_and_explicit_overrides(monkeypatch, start):
    monkeypatch.setenv("ZOROVAL_HASH_USER_ID", "true")
    monkeypatch.setenv("ZOROVAL_USER_ID_SALT", "my-app-salt")

    cfg = resolve(api_key=KEY_A)
    assert cfg.hash_user_id is True
    assert cfg.user_id_salt == "my-app-salt"

    # Explicit False overrides env var.
    assert resolve(api_key=KEY_A, hash_user_id=False).hash_user_id is False
    # Explicit salt overrides env var.
    assert resolve(api_key=KEY_A, user_id_salt="override-salt").user_id_salt == "override-salt"

    assert start()
    with zoroval.turn(input="hi", user_id="alice@example.com") as obs:
        pass
    assert obs.span.attributes["zoroval.user.id"] == "u_a51ab34cc9ea5781"


def test_blank_env_salt_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("ZOROVAL_USER_ID_SALT", "   ")
    cfg = resolve(api_key=KEY_A, hash_user_id=True)
    assert cfg.user_id_salt is None
    assert format_user_id("alice@example.com", hash_user_id=True, salt=cfg.user_id_salt) == "u_e20667920c3736fb"


class _DummyResource:
    def __init__(self, name="OpenAI"):
        self._client = type(name, (), {"base_url": None})()


def test_openai_fallback_chat_and_responses_raw_and_hashed(start):
    assert start(hash_user_id=True, user_id_salt="my-app-salt")
    resource = _DummyResource("OpenAI")

    gen_chat_user = openai_int._chat_start(
        resource,
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "user": "alice@example.com"},
    )
    gen_chat_user.finish()
    assert gen_chat_user.span.attributes["zoroval.user.id"] == "u_a51ab34cc9ea5781"
    assert gen_chat_user.span.attributes["user.id"] == "u_a51ab34cc9ea5781"

    gen_chat_safety = openai_int._chat_start(
        resource,
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "user": "   ",
         "safety_identifier": "alice@example.com"},
    )
    gen_chat_safety.finish()
    assert gen_chat_safety.span.attributes["zoroval.user.id"] == "u_a51ab34cc9ea5781"

    gen_resp = openai_int._responses_start(
        resource,
        {"model": "gpt-5", "input": "hi", "safety_identifier": "alice@example.com"},
    )
    gen_resp.finish()
    assert gen_resp.span.attributes["zoroval.user.id"] == "u_a51ab34cc9ea5781"

    # Explicit conversation user_id always wins.
    with zoroval.conversation("c1", user_id="explicit-user"):
        gen_conv = openai_int._chat_start(
            resource,
            {"model": "gpt-4o", "messages": [], "user": "provider-user"},
        )
        gen_conv.finish()
    expected_explicit = "u_" + hmac.new(b"my-app-salt", b"explicit-user", hashlib.sha256).hexdigest()[:16]
    assert gen_conv.span.attributes["zoroval.user.id"] == expected_explicit

    # Explicit turn user_id wins over provider user even inside a conversation without user_id.
    with zoroval.conversation("c2"):
        with zoroval.turn(input="hi", user_id="turn-user"):
            gen_turn = openai_int._chat_start(
                resource,
                {"model": "gpt-4o", "messages": [], "user": "provider-user"},
            )
            gen_turn.finish()
    assert "zoroval.user.id" not in gen_turn.span.attributes

    # Explicit set_user wins over provider user.
    with zoroval.turn(input="hi"):
        zoroval.set_user("late-user")
        gen_late = openai_int._responses_start(
            resource,
            {"model": "gpt-5", "input": "hi", "user": "provider-user"},
        )
        gen_late.finish()
    assert "zoroval.user.id" not in gen_late.span.attributes


def test_openai_fallback_sends_raw_when_hash_off(start):
    assert start(hash_user_id=False)
    resource = _DummyResource("OpenAI")
    gen = openai_int._chat_start(
        resource,
        {"model": "gpt-4o", "messages": [], "user": "  bob@example.com  "},
    )
    gen.finish()
    assert gen.span.attributes["zoroval.user.id"] == "bob@example.com"
    assert gen.span.attributes["user.id"] == "bob@example.com"


def test_anthropic_fallback_raw_hashed_and_explicit_priority(start):
    assert start(hash_user_id=True)
    resource = _DummyResource("Anthropic")

    gen = anthropic_int._start(
        resource,
        {"model": "claude-sonnet-4-5", "messages": [], "metadata": {"user_id": "alice@example.com"}},
    )
    gen.finish()
    assert gen.span.attributes["zoroval.user.id"] == "u_e20667920c3736fb"
    assert gen.span.attributes["user.id"] == "u_e20667920c3736fb"

    # Also handles object metadata.
    meta_obj = type("Meta", (), {"user_id": "  alice@example.com  "})()
    gen_obj = anthropic_int._start(
        resource,
        {"model": "claude-sonnet-4-5", "messages": [], "metadata": meta_obj},
    )
    gen_obj.finish()
    assert gen_obj.span.attributes["zoroval.user.id"] == "u_e20667920c3736fb"

    # Empty metadata.user_id attaches nothing.
    gen_empty = anthropic_int._start(
        resource,
        {"model": "claude-sonnet-4-5", "messages": [], "metadata": {"user_id": "   "}},
    )
    gen_empty.finish()
    assert "zoroval.user.id" not in gen_empty.span.attributes

    # Explicit conversation user_id always wins.
    with zoroval.conversation("c1", user_id="explicit-user"):
        with zoroval.turn(input="hi"):
            gen_conv = anthropic_int._start(
                resource,
                {"model": "claude-sonnet-4-5", "messages": [], "metadata": {"user_id": "alice@example.com"}},
            )
            gen_conv.finish()
    assert "zoroval.user.id" not in gen_conv.span.attributes

    # When no parent turn is active, explicit conversation user_id is placed on the generation span.
    with zoroval.conversation("c1", user_id="alice@example.com"):
        gen_root = anthropic_int._start(
            resource,
            {"model": "claude-sonnet-4-5", "messages": [], "metadata": {"user_id": "other-user"}},
        )
        gen_root.finish()
    assert gen_root.span.attributes["zoroval.user.id"] == "u_e20667920c3736fb"


def test_detect_finds_user_id_candidates_and_hints_plan(tmp_path):
    (tmp_path / "requirements.txt").write_text("openai\n")
    (tmp_path / "app.py").write_text(
        "def handle(chat_id, user_id):\n"
        "    return client.chat.completions.create(model='gpt-4o', messages=[])\n"
    )
    report = scan(tmp_path)
    assert any(c["name"] == "chat_id" for c in report["chat_id_candidates"])
    assert any(c["name"] == "user_id" for c in report["user_id_candidates"])
    assert any("with zoroval.conversation(chat_id, user_id=user_id):" in step for step in report["plan"])
