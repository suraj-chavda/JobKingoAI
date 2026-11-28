"""Tests for profile match scoring and email extraction."""

from __future__ import annotations

from jobkingoai.job_fetcher import build_profile_queries, extract_apply_email
from jobkingoai.matcher import apply_fast_match, compute_fast_match
from jobkingoai.models import CandidateProfile, JobListing


def test_fast_match_scoring_and_ranking() -> None:
    profile = CandidateProfile(
        full_name="Dev User",
        skills=["Python", "FastAPI", "Docker", "PostgreSQL"],
        target_roles=["Backend Engineer"],
        preferred_remote=True,
    )
    high_job = JobListing(
        id="1",
        title="Senior Backend Engineer (Python)",
        company="CloudCo",
        remote=True,
        tags=["python", "fastapi", "docker"],
        description="Looking for Python, FastAPI, Docker, and PostgreSQL experience.",
    )
    low_job = JobListing(
        id="2",
        title="iOS Swift Developer",
        company="MobileCo",
        remote=False,
        tags=["swift", "ios"],
        description="Build native iOS apps with SwiftUI and Xcode.",
    )
    res_high = compute_fast_match(profile, high_job)
    res_low = compute_fast_match(profile, low_job)
    assert res_high.score > res_low.score
    assert "Python" in res_high.matched_skills

    ranked = apply_fast_match(profile, [low_job, high_job])
    assert ranked[0].id == "1"


def test_extract_apply_email() -> None:
    text = "Ignore noreply@remotive.com. Send your CV to talent@awesomecorp.io today!"
    assert extract_apply_email(text) == "talent@awesomecorp.io"


def test_build_profile_queries() -> None:
    profile = CandidateProfile(
        headline="Fullstack AI Engineer",
        target_roles=["AI Engineer", "Backend Developer"],
        skills=["FastAPI", "Next.js", "AWS"],
    )
    queries = build_profile_queries(profile)
    assert "AI Engineer" in queries
    assert "Fullstack AI Engineer" in queries
    assert "FastAPI" in queries
