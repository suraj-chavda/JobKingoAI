"""Tests for the pre-send Rule Validation Engine."""

from __future__ import annotations

from pathlib import Path

from jobkingoai.models import CandidateProfile, JobListing
from jobkingoai.resume_gen import export_markdown_to_pdf
from jobkingoai.validator import validate_application


def test_validator_passes_strong_human_application(tmp_path: Path) -> None:
    profile = CandidateProfile(
        full_name="Suraj Chavda",
        email="suraj@example.com",
        phone="+91 81602 10479",
        skills=["Python", "FastAPI", "Next.js", "AWS"],
        experience_years=4,
        summary="Full Stack AI Engineer with 4 years of production experience.",
    )
    job = JobListing(
        id="j1",
        title="Full Stack AI Engineer",
        company="GammaGraph",
        apply_email="hiring@gammagraph.io",
        match_score=88,
        matched_skills=["Python", "FastAPI", "Next.js"],
    )
    resume_md = "# SURAJ CHAVDA\n## PROFESSIONAL SUMMARY\nFull Stack AI Engineer.\n## SKILLS\nPython, FastAPI, Next.js, AWS\n"
    pdf_path = export_markdown_to_pdf(resume_md, tmp_path / "suraj.pdf")
    cover = (
        "Hi GammaGraph team, I am applying for the Full Stack AI Engineer role at GammaGraph. "
        "I have 4 years of experience building production systems in Python, FastAPI, Next.js, and AWS. "
        "I have shipped real AI agent workflows and scalable REST APIs for paying users. "
        "My resume is attached and I would be glad to walk through my work. Best, Suraj Chavda"
    )
    report = validate_application(
        profile=profile,
        job=job,
        resume_md=resume_md,
        cover_letter=cover,
        subject="Application for Full Stack AI Engineer - Suraj Chavda",
        to_email="hiring@gammagraph.io",
        pdf_path=pdf_path,
    )
    assert report.passed is True
    assert report.total_score >= 90


def test_validator_blocks_ai_cliches_em_dash_and_low_match() -> None:
    profile = CandidateProfile(full_name="Test User", email="t@example.com", skills=["Python"])
    job = JobListing(
        id="j2",
        title="Rust Kernel Engineer",
        company="CoreSystems",
        apply_email="noreply@coresystems.io",
        match_score=25,
        missing_skills=["Rust", "Linux Kernel"],
    )
    cover = "I am thrilled to apply \u2014 let us delve into synergy at an esteemed organization."
    report = validate_application(
        profile=profile,
        job=job,
        resume_md="# TEST USER\nTODO insert skills",
        cover_letter=cover,
        subject="Application",
        to_email="noreply@coresystems.io",
    )
    assert report.passed is False
    assert report.total_score < 75
    failed_names = {c.name for c in report.checks if c.status == "FAIL"}
    assert "Human Tone & Anti-AI Check" in failed_names
    assert "Skills & Requirement Match" in failed_names
