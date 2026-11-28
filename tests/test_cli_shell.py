"""Tests for the text-first interactive JobKingoAIShell CLI."""

from __future__ import annotations

from pathlib import Path

from jobkingoai.cli_repl import JobKingoAIShell
from jobkingoai.config import AppConfig
from jobkingoai.database import JobDatabase
from jobkingoai.models import JobListing


def test_cli_shell_commands(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JOBKINGOAI_HOME", str(tmp_path))
    cfg = AppConfig()
    cfg.profile.full_name = "Suraj Chavda"
    cfg.profile.skills = ["Python", "FastAPI", "Next.js"]
    db = JobDatabase(tmp_path / "cli_test.db")
    db.upsert_jobs(
        [
            JobListing(
                id="j1",
                title="Full Stack AI Engineer",
                company="Acme AI",
                apply_email="jobs@acme.ai",
                match_score=95,
            )
        ]
    )

    shell = JobKingoAIShell(config=cfg, db=db)
    assert shell.handle_line("/help") is True
    assert shell.handle_line("/jobs") is True
    assert shell.handle_line("/validate 1") is True
    assert shell.handle_line("/tracker") is True
    assert shell.handle_line("/resume 1") is True
    assert len(list((tmp_path / "resumes").glob("*.pdf"))) == 1
    assert shell.handle_line("/exit") is False
    db.close()
