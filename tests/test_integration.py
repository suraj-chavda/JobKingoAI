"""End-to-end integration tests covering Phases 1 through 4."""

from __future__ import annotations

import json
import threading
import urllib.request
from email import message_from_string
from pathlib import Path

import httpx
import pytest

from jobkingoai.config import AppConfig
from jobkingoai.database import CURRENT_SCHEMA_VERSION, JobDatabase
from jobkingoai.emailer import send_application_email
from jobkingoai.followup import draft_followup_email, send_followup_email
from jobkingoai.interview import generate_interview_prep
from jobkingoai.job_fetcher import deduplicate_jobs
from jobkingoai.matcher import compute_fast_match
from jobkingoai.models import ApplicationRecord, CandidateProfile, JobListing, SMTPConfig
from jobkingoai.resume_gen import export_markdown_to_pdf, generate_cover_letter, generate_tailored_resume_markdown
from jobkingoai.retry import async_retry
from jobkingoai.validator import validate_application, verify_recruiter_email
from jobkingoai.web import WebAppContext, dispatch_web_request


@pytest.mark.asyncio
async def test_phase1_mime_validation_recruiter_and_dedup_prevent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JOBKINGOAI_HOME", str(tmp_path))

    # Recruiter email verification
    assert verify_recruiter_email("hiring@acme.io")[0] is True
    assert verify_recruiter_email("noreply@acme.io")[0] is False
    assert verify_recruiter_email("bad@mailinator.com")[0] is False

    profile = CandidateProfile(
        full_name="Suraj Chavda",
        email="suraj@devmail.io",
        phone="+91 99999 00000",
        skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        target_roles=["Backend Engineer"],
        experience_years=4,
        experience_text="Built FastAPI microservices with PostgreSQL and Docker.",
        summary="Backend engineer with 4 years in Python and FastAPI.",
        min_salary=100000,
    )
    job = JobListing(
        id="job_1",
        title="Senior Backend Engineer",
        company="Acme Corp",
        apply_email="talent@acme.io",
        salary="$120k - $150k",
        description="Looking for 3+ years Python, FastAPI, Postgres, k8s.",
    )

    # Phase 2: semantic + evidence + salary/experience matching
    m = compute_fast_match(profile, job)
    assert m.score >= 70
    assert "Python" in m.skill_evidence
    assert "Strong fit" in m.experience_fit
    assert "Meets target" in m.salary_fit
    job.match_score = m.score
    job.matched_skills = m.matched_skills

    md = await generate_tailored_resume_markdown(profile, job, llm_client=None)
    pdf_path = export_markdown_to_pdf(md, tmp_path / "resume.pdf")
    cover = await generate_cover_letter(profile, job, llm_client=None)
    subject = f"Application for {job.title} - {profile.full_name}"

    report = validate_application(
        profile=profile,
        job=job,
        resume_md=md,
        cover_letter=cover,
        subject=subject,
        to_email=job.apply_email,
        pdf_path=pdf_path,
    )
    assert report.passed is True

    # Phase 1: MIME email structure in Dry-Run .eml
    smtp = SMTPConfig(dry_run=True)
    ok, msg = send_application_email(
        smtp_cfg=smtp,
        to_email=job.apply_email,
        subject=subject,
        body=cover,
        attachment_path=pdf_path,
        candidate_name=profile.full_name,
        candidate_email=profile.email,
    )
    assert ok is True
    eml_files = list((tmp_path / "outbox").glob("*.eml"))
    assert len(eml_files) == 1
    parsed = message_from_string(eml_files[0].read_text(encoding="utf-8"))
    assert parsed.is_multipart()
    assert parsed["Message-ID"] is not None
    assert parsed["Date"] is not None
    assert "talent@acme.io" in parsed["To"]

    # Phase 1 & 3: DB migrations, duplicate prevention, analytics
    db = JobDatabase(tmp_path / "test.db")
    assert db.get_schema_version() == CURRENT_SCHEMA_VERSION
    db.upsert_jobs([job])
    db.record_application(
        ApplicationRecord(
            job_id=job.id,
            job_title=job.title,
            company=job.company,
            apply_email=job.apply_email,
            match_score=job.match_score,
            status="Emailed",
            resume_path=str(pdf_path),
            cover_letter=cover,
        )
    )
    dup = db.has_applied(job_id=job.id, apply_email=job.apply_email, company=job.company, title=job.title)
    assert dup is not None
    analytics = db.get_analytics()
    assert analytics["total_apps"] == 1
    assert analytics["sent_total"] == 1
    db.close()


def test_phase2_job_deduplication() -> None:
    j1 = JobListing(id="1", title="Python Engineer (Remote)", company="Acme Inc.", description="short")
    j2 = JobListing(
        id="2",
        title="Python Engineer",
        company="Acme",
        apply_email="jobs@acme.io",
        salary="$130k",
        description="much longer job description with details",
    )
    deduped = deduplicate_jobs([j1, j2])
    assert len(deduped) == 1
    assert deduped[0].apply_email == "jobs@acme.io"
    assert deduped[0].salary == "$130k"


@pytest.mark.asyncio
async def test_phase3_retry_handles_rate_limit() -> None:
    calls = {"n": 0}

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 2:
            req = httpx.Request("GET", "https://example.org")
            resp = httpx.Response(429, headers={"Retry-After": "0"}, request=req)
            raise httpx.HTTPStatusError("rate limited", request=req, response=resp)
        return "ok"

    res = await async_retry(flaky, retries=3, base_delay=0.01)
    assert res == "ok"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_phase4_interview_followup_and_web_dashboard(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JOBKINGOAI_HOME", str(tmp_path))
    cfg = AppConfig()
    cfg.llm.provider = "openai"
    cfg.llm.api_keys["openai"] = "test-key"
    cfg.profile = CandidateProfile(
        full_name="Suraj Chavda",
        email="suraj@devmail.io",
        skills=["Python", "FastAPI"],
        experience_years=4,
    )
    cfg.smtp.dry_run = True
    db = JobDatabase(tmp_path / "web.db")
    job = JobListing(
        id="j10",
        title="AI Engineer",
        company="NovaAI",
        apply_email="hr@novaai.io",
        matched_skills=["Python", "FastAPI"],
        match_score=90,
    )
    db.upsert_jobs([job])
    app_id = db.record_application(
        ApplicationRecord(
            job_id="j10",
            job_title="AI Engineer",
            company="NovaAI",
            apply_email="hr@novaai.io",
            match_score=90,
            status="Emailed",
        )
    )

    # Interview prep
    prep = await generate_interview_prep(cfg.profile, job, llm_client=None)
    assert len(prep["technical_questions"]) >= 3
    assert len(prep["behavioral_questions"]) >= 3

    # Follow-up automation
    apps = db.list_applications()
    subj, body = await draft_followup_email(cfg.profile, apps[0], llm_client=None)
    ok, _msg = send_followup_email(cfg.smtp, apps[0], subj, body, cfg.profile, db)
    assert ok is True

    # Responsive web dashboard & REST API (in-process)
    ctx = WebAppContext(config=cfg, db=db)
    status, _ct, html = dispatch_web_request(ctx, "GET", "/")
    assert status == 200
    assert "JobKingoAI" in html
    assert "viewport" in html

    status, _ct, analytics = dispatch_web_request(ctx, "GET", "/api/analytics")
    assert status == 200
    assert analytics["total_apps"] == 1

    status, _ct, res = dispatch_web_request(
        ctx, "POST", "/api/applications/status", {"id": app_id, "status": "Interview"}
    )
    assert status == 200 and res["ok"] is True
    assert db.list_applications()[0].status == "Interview"

    # Web chat executing "generate resume" and persisting assistant reply
    status, _ct, chat_res = dispatch_web_request(ctx, "POST", "/api/chat", {"message": "generate resume"})
    assert status == 200
    assert chat_res["action"] == "resume"
    assert "Generated ATS-standard PDF resume" in chat_res["reply"]

    status, _ct, res_list = dispatch_web_request(ctx, "GET", "/api/resumes")
    assert status == 200 and len(res_list) >= 1
    fname = res_list[0]["name"]

    status, _ct, r_content = dispatch_web_request(ctx, "GET", f"/api/resumes/content?file={fname}")
    assert status == 200 and "Suraj Chavda" in r_content["markdown"]

    status, _ct, ai_match = dispatch_web_request(ctx, "POST", "/api/jobs/ai-match", {"job_index": 1})
    assert status == 200 and ai_match["score"] >= 0

    status, _ct, settings_res = dispatch_web_request(ctx, "GET", "/api/settings")
    assert status == 200 and settings_res["profile_score"] > 0

    status, _ct, af_res = dispatch_web_request(
        ctx,
        "POST",
        "/api/settings/profile/autofill",
        {"resume_text": "# Jane Doe\n*Backend Engineer*\njane@dev.io\n## SKILLS\nPython, FastAPI, Docker"},
    )
    assert status == 200 and af_res["ok"] is True

    status, _ct, sent_res = dispatch_web_request(ctx, "GET", "/api/sent-mails")
    assert status == 200 and len(sent_res) == 1

    status, _ct, clr_res = dispatch_web_request(ctx, "POST", "/api/data/clear", {"scope": "jobs"})
    assert status == 200 and clr_res["ok"] is True
    assert len(db.list_jobs()) == 0

    # Mandatory AI enforcement: unconfigured context is blocked (403)
    unconfigured_ctx = WebAppContext(config=AppConfig(), db=db)
    st_blocked, _ct, err_body = dispatch_web_request(unconfigured_ctx, "POST", "/api/chat", {"message": "hi"})
    assert st_blocked == 403 and "mandatory" in err_body["error"].lower()
    db.close()
