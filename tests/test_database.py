"""Tests for SQLite database persistence."""

from __future__ import annotations

from pathlib import Path

from jobkingoai.database import JobDatabase
from jobkingoai.models import ApplicationRecord, JobListing


def test_database_jobs_and_applications(tmp_path: Path) -> None:
    db = JobDatabase(tmp_path / "test.db")
    job = JobListing(
        id="job1",
        title="Senior Python Engineer",
        company="Acme AI",
        location="Remote",
        apply_email="jobs@acme.ai",
        match_score=88,
        matched_skills=["Python"],
    )
    db.upsert_jobs([job])
    fetched = db.list_jobs()
    assert len(fetched) == 1
    assert fetched[0].company == "Acme AI"
    assert fetched[0].match_score == 88

    app_id = db.record_application(
        ApplicationRecord(
            job_id="job1",
            job_title="Senior Python Engineer",
            company="Acme AI",
            apply_email="jobs@acme.ai",
            match_score=88,
            status="Emailed",
        )
    )
    assert app_id >= 1
    db.update_application_status(app_id, "Interview", "Scheduled call")
    apps = db.list_applications()
    assert apps[0].status == "Interview"

    stats = db.get_stats()
    assert stats["total_jobs"] == 1
    assert stats["high_match"] == 1
    assert stats["interviews"] == 1
    db.close()
