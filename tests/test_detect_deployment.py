import json

from zoroval.cli.main import main


def test_detect_production_plan_reuses_a_verified_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ZOROVAL_SETUP", raising=False)
    monkeypatch.delenv("ZOROVAL_INGEST_KEY", raising=False)
    (tmp_path / "Dockerfile").write_text("FROM python:3.12\n")
    local_key = "local-key-for-test"
    (tmp_path / ".env").write_text(f"ZOROVAL_INGEST_KEY={local_key}\n")

    assert main(["detect", str(tmp_path), "--json"]) == 0
    output = capsys.readouterr().out
    assert local_key not in output
    plan = json.loads(output)["plan"]
    assert any("run `zoroval login` only if no key is configured" in step for step in plan)
    production = next(step for step in plan if "production deployment" in step)
    assert "authorized production deployment to the same Zoroval project and ingest endpoint" in production
    assert "use the host's configured `ZOROVAL_INGEST_KEY`. If it is missing, transfer the verified key" in production
    assert "from `.env`, `.env.local` or `.dev.vars` through the host's secret or environment variable" in production
    assert "without printing or committing it" in production
    assert "only if the user explicitly requests a separate production key or a different Zoroval project" in production
