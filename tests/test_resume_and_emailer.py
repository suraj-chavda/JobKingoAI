"""Tests for resume generation, PDF export, and SMTP dry-run emailer."""

from __future__ import annotations

from pathlib import Path

import pytest

from jobkingoai.emailer import build_gmail_compose_url, build_mailto_url, send_application_email
from jobkingoai.models import CandidateProfile, JobListing, SMTPConfig
from jobkingoai.resume_gen import (
    export_markdown_to_pdf,
    extract_text_from_file,
    generate_cover_letter,
    generate_tailored_resume_markdown,
    sanitize_human_text,
)


@pytest.mark.asyncio
async def test_resume_pdf_and_dry_run_email(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JOBKINGOAI_HOME", str(tmp_path))
    profile = CandidateProfile(
        full_name="Grace Hopper",
        email="grace@example.com",
        skills=["Python", "Compilers", "COBOL"],
        experience_years=10,
        summary="Pioneer in compiler design & systems engineering.",
    )
    job = JobListing(
        id="j1",
        title="Staff Systems Engineer",
        company="DeepTech",
        apply_email="careers@deeptech.io",
        description="Seeking systems & compiler experts.",
    )

    md = await generate_tailored_resume_markdown(profile, job, llm_client=None)
    assert "Grace Hopper" in md

    pdf_path = export_markdown_to_pdf(md, tmp_path / "grace_resume.pdf")
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 500

    extracted = extract_text_from_file(pdf_path)
    assert "GRACE HOPPER" in extracted

    cover = await generate_cover_letter(profile, job, llm_client=None)
    assert "DeepTech" in cover
    assert "\u2014" not in md
    assert "\u2014" not in cover
    assert sanitize_human_text("Hello \u2014 World \u2013 Test") == "Hello - World - Test"

    smtp = SMTPConfig(dry_run=True)
    ok, msg = send_application_email(
        smtp_cfg=smtp,
        to_email="careers@deeptech.io",
        subject="Application for Staff Systems Engineer",
        body=cover,
        attachment_path=pdf_path,
        candidate_name=profile.full_name,
        candidate_email=profile.email,
    )
    assert ok is True
    assert "Dry-Run preview saved" in msg
    outbox_files = list((tmp_path / "outbox").glob("*.eml"))
    assert len(outbox_files) == 1

    # Placeholders must always be blocked before sending
    ok_bad, msg_bad = send_application_email(
        smtp_cfg=smtp,
        to_email="careers@deeptech.io",
        subject="Application for [Role]",
        body="Hi [Company], I am [Your Name].",
    )
    assert ok_bad is False
    assert "placeholder" in msg_bad.lower()

    ok_m, uri = build_mailto_url("careers@deeptech.io", "Application", "Hi DeepTech team, attached is my resume.")
    assert ok_m is True and uri.startswith("mailto:careers%40deeptech.io?")
    ok_g, gurl = build_gmail_compose_url("careers@deeptech.io", "Application", "Hi DeepTech team.")
    assert ok_g is True and "mail.google.com" in gurl
    assert build_mailto_url("careers@deeptech.io", "Hi [Company]", "Body")[0] is False
