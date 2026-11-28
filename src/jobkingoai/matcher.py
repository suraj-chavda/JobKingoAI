"""Profile-to-job match scoring engine (instant heuristic + deep AI analysis)."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Set

from jobkingoai.llm import LLMClient
from jobkingoai.models import CandidateProfile, JobListing, MatchResult

COMMON_TECH_KEYWORDS: Set[str] = {
    "python", "javascript", "typescript", "react", "node.js", "nodejs", "next.js",
    "fastapi", "django", "flask", "go", "golang", "rust", "java", "kotlin", "swift",
    "c++", "c#", ".net", "sql", "postgresql", "mysql", "mongodb", "redis", "docker",
    "kubernetes", "aws", "gcp", "azure", "terraform", "linux", "git", "graphql",
    "rest", "llm", "ai", "ml", "pytorch", "tensorflow", "langchain", "pandas",
    "spark", "kafka", "ci/cd", "devops", "agile", "tailwind", "html", "css",
}


def _contains_term(text: str, term: str) -> bool:
    escaped = re.escape(term.lower().strip())
    if not escaped:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text))


def compute_fast_match(profile: CandidateProfile, job: JobListing) -> MatchResult:
    """Compute an instant 0-100 match score using profile skills, roles, and preferences."""
    if not profile.skills and not profile.target_roles and not profile.summary:
        return MatchResult(
            score=50,
            summary="Complete your profile to unlock personalized match scores.",
            used_llm=False,
        )

    haystack = f"{job.title} {' '.join(job.tags)} {job.description}".lower()
    title_lower = job.title.lower()

    matched_skills: List[str] = []
    for skill in profile.skills:
        s = skill.strip()
        if s and _contains_term(haystack, s):
            matched_skills.append(s)

    # Skill score (up to 55 pts)
    if profile.skills:
        skill_ratio = len(matched_skills) / max(1, min(len(profile.skills), 8))
        skill_pts = min(55, int(round(skill_ratio * 55)))
    else:
        skill_pts = 25

    # Role alignment score (up to 30 pts)
    role_pts = 0
    if profile.target_roles:
        for role in profile.target_roles:
            tokens = [t for t in role.lower().split() if len(t) > 2]
            if not tokens:
                continue
            hits = sum(1 for t in tokens if t in title_lower)
            if hits == len(tokens):
                role_pts = 30
                break
            if hits > 0:
                role_pts = max(role_pts, int(30 * (hits / len(tokens))))
    else:
        role_pts = 15

    # Remote / preference bonus (up to 15 pts)
    pref_pts = 15 if (profile.preferred_remote and job.remote) or not profile.preferred_remote else 5

    score = max(5, min(99, skill_pts + role_pts + pref_pts))

    # Identify notable skills mentioned in the job that user doesn't list
    user_skills_lower = {s.lower().strip() for s in profile.skills}
    missing_skills: List[str] = []
    for kw in sorted(COMMON_TECH_KEYWORDS):
        if kw not in user_skills_lower and _contains_term(haystack, kw):
            missing_skills.append(kw)
        if len(missing_skills) >= 6:
            break

    summary = (
        f"Matched {len(matched_skills)} of your skills"
        + (f" ({', '.join(matched_skills[:4])})" if matched_skills else "")
        + (f" | Role fit: {role_pts}/30" if profile.target_roles else "")
    )
    return MatchResult(
        score=score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        summary=summary,
        used_llm=False,
    )


def apply_fast_match(profile: CandidateProfile, jobs: List[JobListing]) -> List[JobListing]:
    """Score all jobs in-place and return them sorted highest-match first."""
    for job in jobs:
        res = compute_fast_match(profile, job)
        job.match_score = res.score
        job.matched_skills = res.matched_skills
        job.missing_skills = res.missing_skills
    return sorted(jobs, key=lambda j: j.match_score, reverse=True)


async def compute_ai_match(
    profile: CandidateProfile,
    job: JobListing,
    llm_client: Optional[LLMClient],
) -> MatchResult:
    """Use the configured LLM for deep match analysis, with heuristic fallback."""
    fast = compute_fast_match(profile, job)
    if llm_client is None or not llm_client.is_ready():
        return fast

    prompt = f"""Analyze how well this candidate matches the job listing.
Return ONLY valid JSON with keys:
- "score": integer 0-100
- "matched_skills": list of strings
- "missing_skills": list of strings
- "summary": concise 2-sentence match assessment
- "tailored_pitch": 2-sentence personalized pitch the candidate can use in an email

CANDIDATE:
Name: {profile.full_name}
Headline: {profile.headline}
Years Experience: {profile.experience_years}
Skills: {', '.join(profile.skills)}
Target Roles: {', '.join(profile.target_roles)}
Summary: {profile.summary[:600]}

JOB:
Title: {job.title}
Company: {job.company}
Location: {job.location}
Tags: {', '.join(job.tags)}
Description: {job.description[:2200]}
"""
    try:
        raw = await llm_client.complete(
            prompt=prompt,
            system_prompt="You are an expert technical recruiter. Output strictly valid JSON.",
            json_mode=True,
        )
        # Strip markdown fences if model wrapped JSON
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
        data = json.loads(cleaned)
        return MatchResult(
            score=max(0, min(100, int(data.get("score", fast.score)))),
            matched_skills=[str(x) for x in data.get("matched_skills", fast.matched_skills)][:10],
            missing_skills=[str(x) for x in data.get("missing_skills", fast.missing_skills)][:8],
            summary=str(data.get("summary", fast.summary)),
            tailored_pitch=str(data.get("tailored_pitch", "")),
            used_llm=True,
        )
    except Exception:
        return fast
