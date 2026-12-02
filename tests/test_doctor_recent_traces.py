"""`zoroval doctor` recent app traces check, --since and --min-turns."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from zoroval.cli import doctor
from zoroval.cli.main import build_parser

KEY = "zv_ingest_" + "a" * 12 + "_" + "B" * 32


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeTransport:
    """Scripted gateway. `window` is called with the poll number and returns the `since` block."""

    window = staticmethod(lambda poll: {})
    instances: list["FakeTransport"] = []

    def __init__(self, cfg):
        self.cfg = cfg
        self.polls = 0
        self.urls: list[str] = []
        FakeTransport.instances.append(self)

    def get_json(self, path, *, timeout=10.0):
        self.urls.append(path)
        query = parse_qs(urlparse(path).query)
        if "batch_id" in query:
            return 200, {"batch": {"status": "done", "trace_ids": ["t1"], "spans_received": 4},
                         "since": {"turns": 2, "traces": 1}}
        if path == "/v1/ingest/status":
            return 200, {"project_key": "p"}
        if "since" in query and re.search(r"T", query["since"][0]):
            self.polls += 1
            return 200, {"first_trace_received_at": "2026-12-01T00:00:00Z", "since": type(self).window(self.polls)}
        return 200, {}

    def compress(self, raw):
        return raw

    def encode_spans(self, spans, extras):
        return b""

    def send(self, *a, **k):
        return type("R", (), {"ok": True, "status": 200, "reason": ""})()


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    clock = FakeClock()
    monkeypatch.setattr(doctor.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(doctor.time, "sleep", clock.sleep)
    monkeypatch.setattr(doctor, "Transport", FakeTransport)
    ledger_dir = tmp_path / "tmp"
    ledger_dir.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(ledger_dir))
    monkeypatch.setenv("ZOROVAL_INGEST_KEY", KEY)
    FakeTransport.instances = []

    def go(window, **kw):
        FakeTransport.window = staticmethod(window)
        args = dict(root=tmp_path, env_file=Path(".env"), ingest_url="https://x.test", timeout=5, wait=0)
        args.update(kw)
        report = doctor.run(**args)
        return report, clock

    return go


def _check(report, name):
    return next(c for c in report.checks if c["check"] == name)


def test_check_order_and_json_shape(gateway):
    report, _ = gateway(lambda poll: {"turns": 4, "traces": 3})
    names = [c["check"] for c in report.checks]
    assert names.index("first trace received") + 1 == names.index("recent app traces")
    assert names[-1] == "recent app traces"
    assert set(report.checks[0]) == {"level", "check", "detail"}


def test_recent_traces_before_doctor_started_pass_without_waiting(gateway):
    # 2 own turns + 1 own trace, plus a 2 turn app chat that arrived before doctor started.
    report, clock = gateway(lambda poll: {"turns": 4, "traces": 2}, wait=60, min_turns=2)
    check = _check(report, "recent app traces")
    assert check["level"] == "pass"
    assert check["detail"] == "2 turns in 1 trace arrived from the app in the last 5m"
    assert clock.now == 1000.0  # never slept


def test_own_test_trace_is_subtracted_and_old_first_trace_warns(gateway):
    # Only doctor's own 2 turns and 1 trace are in the window; first_trace_received_at is old.
    report, _ = gateway(lambda poll: {"turns": 2, "traces": 1})
    assert _check(report, "first trace received")["level"] == "pass"
    check = _check(report, "recent app traces")
    assert check["level"] == "warn"
    assert "no app turns arrived in the last 5m" in check["detail"]
    assert "zoroval doctor --wait 60 --min-turns 2" in check["detail"]
    assert report.ok


def test_no_test_trace_does_not_subtract(gateway):
    report, _ = gateway(lambda poll: {"turns": 2, "traces": 1}, skip_test_trace=True, min_turns=2)
    assert _check(report, "recent app traces")["detail"].startswith("2 turns in 1 trace")


def test_staggered_turns_do_not_exit_after_first_turn(gateway):
    def window(poll):
        # polls 1-2: nothing; poll 3: turn 1; poll 4: still turn 1; poll 5: turn 2 (plus own 2 turns)
        app = {1: 0, 2: 0, 3: 1, 4: 1}.get(poll, 2)
        return {"turns": 2 + app, "traces": 1 + (1 if app else 0)}

    report, clock = gateway(window, wait=60, min_turns=2)
    check = _check(report, "recent app traces")
    assert check["level"] == "pass"
    assert check["detail"] == "2 turns in 1 trace arrived from the app in the last 5m"
    assert FakeTransport.instances[0].polls == 5
    assert clock.now < 1060.0


def test_partial_turns_warn_when_wait_expires(gateway):
    report, clock = gateway(lambda poll: {"turns": 3, "traces": 2}, wait=5, min_turns=2)
    check = _check(report, "recent app traces")
    assert check["level"] == "warn"
    assert check["detail"].startswith("only 1 of 2 expected turns arrived in 1 trace in the last 5m")
    assert clock.now >= 1005.0


def test_ungrouped_turns_warn_even_when_count_met(gateway):
    report, _ = gateway(lambda poll: {"turns": 4, "traces": 3, "ungrouped_turns": 2}, min_turns=2)
    check = _check(report, "recent app traces")
    assert check["level"] == "warn"
    assert "2 turns in 2 traces" in check["detail"] and "2 ungrouped" in check["detail"]


def test_window_uses_since_seconds(gateway):
    gateway(lambda poll: {"turns": 4, "traces": 2}, since_s=3600)
    urls = [u for u in FakeTransport.instances[0].urls if "since=" in u and "batch_id" not in u]
    assert urls  # the recent poll asks for a window start, not the 24 h one
    report, _ = gateway(lambda poll: {"turns": 4, "traces": 2}, since_s=3600)
    assert "in the last 1h" in _check(report, "recent app traces")["detail"]


@pytest.mark.parametrize("raw,seconds", [("300", 300.0), ("45", 45.0), ("60s", 60.0), ("5m", 300.0),
                                         ("1h", 3600.0), ("2H", 7200.0), ("0.5m", 30.0)])
def test_parse_duration(raw, seconds):
    assert doctor.parse_duration(raw) == seconds


@pytest.mark.parametrize("raw", ["", "abc", "5x", "m", "0", "-5m", "inf", "1d"])
def test_parse_duration_rejects_invalid(raw):
    with pytest.raises(ValueError):
        doctor.parse_duration(raw)


def test_cli_flags_defaults_and_values():
    parser = build_parser()
    args = parser.parse_args(["doctor"])
    assert (args.since, args.min_turns) == (300.0, 1)
    args = parser.parse_args(["doctor", "--since", "1h", "--min-turns", "2", "--wait", "60"])
    assert (args.since, args.min_turns) == (3600.0, 2)


@pytest.mark.parametrize("argv", [["--since", "soon"], ["--since", "0"], ["--min-turns", "0"],
                                  ["--min-turns", "-1"], ["--min-turns", "two"]])
def test_cli_rejects_invalid_flags(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["doctor", *argv])
    assert exc.value.code == 2
    assert "invalid" in capsys.readouterr().err


def test_earlier_doctor_run_is_not_counted_as_app_traffic(gateway):
    # Run 1 sends 2 test turns, the app sends nothing, run 2 sends 2 more. The gateway sees all 4.
    gateway(lambda poll: {"turns": 2, "traces": 1})
    report, _ = gateway(lambda poll: {"turns": 4, "traces": 2}, min_turns=2)
    check = _check(report, "recent app traces")
    assert check["level"] == "warn"
    assert "no app turns arrived" in check["detail"]


def test_app_turns_between_two_doctor_runs_pass(gateway):
    gateway(lambda poll: {"turns": 2, "traces": 1})
    # 4 test turns / 2 test traces plus a 2 turn app chat in 1 trace.
    report, _ = gateway(lambda poll: {"turns": 6, "traces": 3}, min_turns=2)
    check = _check(report, "recent app traces")
    assert check["level"] == "pass"
    assert check["detail"] == "2 turns in 1 trace arrived from the app in the last 5m"


def test_unwritable_temp_folder_still_subtracts_this_run(gateway, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "missing" / "dir"))
    report, _ = gateway(lambda poll: {"turns": 2, "traces": 1}, min_turns=2)
    assert "no app turns arrived" in _check(report, "recent app traces")["detail"]
