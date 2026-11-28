"""Profile-to-job match scoring engine (semantic matching, skill evidence, salary/experience fit, and AI deep match)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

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

TECH_SYNONYMS: Dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "nodejs": "node.js",
    "node": "node.js",
    "reactjs": "react",
    "nextjs": "next.js",
    "golang": "go",
    "genai": "llm",
    "generative ai": "llm",
    "machine learning": "ml",
    "artificial intelligence": "ai",
    "amazon web services": "aws",
    "google cloud": "gcp",
}

STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "you", "your", "are",
    "will", "have", "has", "our", "who", "all", "can", "able", "work", "team",
    "role", "job", "experience", "years", "using", "build", "building",
}


def _normalize_token(tok: str) -> str:
    t = tok.lower().strip()
    return TECH_SYNONYMS.get(t, t)


def _tokenize_semantic(text: str) -> List[str]:
    raw = re.findall(r"[a-zA-Z0-9.+#/-]{2,}", text.lower())
    out: List[str] = []
    for tok in raw:
        norm = _normalize_token(tok)
        if norm not in STOPWORDS and len(norm) >= 2:
            out.append(norm)
    return out


def semantic_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute cosine similarity (0.0 - 1.0) over synonym-normalized tokens."""
    toks_a = _tokenize_semantic(text_a)
    toks_b = _tokenize_semantic(text_b)
    if not toks_a or not toks_b:
        return 0.0
    ca = Counter(toks_a)
    cb = Counter(toks_b)
    shared = set(ca.keys()) & set(cb.keys())
    dot = sum(ca[k] * cb[k] for k in shared)
    mag_a = math.sqrt(sum(v * v for v in ca.values()))
    mag_b = math.sqrt(sum(v * v for v in cb.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _contains_term(text: str, term: str) -> bool:
    norm = _normalize_token(term)
    candidates = {term.lower().strip(), norm}
    for k, v in TECH_SYNONYMS.items():
        if v == norm:
            candidates.add(k)
    for cand in candidates:
        escaped = re.escape(cand)
        if escaped and re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text):
            return True
    return False


def parse_experience_years(text: str) -> Optional[int]:
    """Extract minimum required years of experience from job title/description."""
    if not text:
        return None
    m = re.search(r"(\d{1,2})\s*(?:\+|-\s*\d+)?\s*(?:years?|yrs?)\b", text, flags=re.IGNORECASE)
    if m:
        return min(20, int(m.group(1)))
    low = text.lower()
    if any(w in low for w in ("staff", "principal", "lead")):
        return 6
    if "senior" in low or "sr." in low:
        return 4
    if "junior" in low or "entry" in low or "intern" in low:
        return 0
    return None


def parse_salary_range(text: str) -> Optional[Tuple[int, int]]:
    """Extract annualized salary range (min, max) from salary/description text."""
    if not text:
        return None
    matches = re.findall(r"[\$€£₹]?\s*(\d{2,3}(?:,\d{3})+|\d{2,3}\s*[kK])\b", text)
    nums: List[int] = []
    for raw in matches:
        cleaned = raw.lower().replace(",", "").strip()
        if cleaned.endswith("k"):
            val = int(cleaned[:-1].strip()) * 1000
        else:
            val = int(cleaned)
        if 15000 <= val <= 1000000:
            nums.append(val)
    if not nums:
        return None
    return min(nums), max(nums)


def extract_skill_evidence(
    profile: CandidateProfile,
    matched_skills: List[str],
) -> Dict[str, List[str]]:
    """Map each matched skill to concrete evidence lines from the candidate's profile/resume."""
    evidence: Dict[str, List[str]] = {}
    corpus_lines = [
        line.strip()
        for line in f"{profile.headline}\n{profile.summary}\n{profile.experience_text}".splitlines()
        if line.strip()
    ]
    for skill in matched_skills:
        hits: List[str] = []
        for line in corpus_lines:
            if _contains_term(line.lower(), skill):
                hits.append(line[:140])
            if len(hits) >= 2:
                break
        if not hits and skill in profile.skills:
            hits.append(f"Listed in core profile skills ({profile.experience_years or 1}+ yrs)")
        if hits:
            evidence[skill] = hits
    return evidence


def compute_fast_match(profile: CandidateProfile, job: JobListing) -> MatchResult:
    """Compute an instant 0-100 match score with semantic overlap, skill evidence, and salary/experience fit."""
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

    # 1. Skill score (up to 45 pts)
    if profile.skills:
        skill_ratio = len(matched_skills) / max(1, min(len(profile.skills), 8))
        skill_pts = min(45, int(round(skill_ratio * 45)))
    else:
        skill_pts = 20

    # 2. Semantic similarity (up to 15 pts)
    profile_doc = f"{profile.headline} {' '.join(profile.target_roles)} {' '.join(profile.skills)} {profile.summary} {profile.experience_text[:600]}"
    job_doc = f"{job.title} {' '.join(job.tags)} {job.description[:1200]}"
    sem_sim = semantic_cosine_similarity(profile_doc, job_doc)
    sem_pts = min(15, int(round(sem_sim * 35)))

    # 3. Role alignment score (up to 25 pts)
    role_pts = 0
    if profile.target_roles:
        for role in profile.target_roles:
            tokens = [t for t in role.lower().split() if len(t) > 2]
            if not tokens:
                continue
            hits = sum(1 for t in tokens if t in title_lower)
            if hits == len(tokens):
                role_pts = 25
                break
            if hits > 0:
                role_pts = max(role_pts, int(25 * (hits / len(tokens))))
    else:
        role_pts = 12

    # 4. Experience & Remote/Salary fit (up to 15 pts)
    req_years = parse_experience_years(f"{job.title}\n{job.description[:1200]}")
    exp_pts = 8
    exp_fit = "Not specified"
    if req_years is not None:
        if profile.experience_years >= req_years:
            exp_pts = 10
            exp_fit = f"Strong fit ({profile.experience_years} yrs vs {req_years}+ yrs)"
        elif profile.experience_years + 1 >= req_years:
            exp_pts = 7
            exp_fit = f"Close fit ({profile.experience_years} yrs vs {req_years}+ yrs)"
        else:
            exp_pts = 3
            exp_fit = f"Stretch ({profile.experience_years} yrs vs {req_years}+ yrs)"

    sal_range = parse_salary_range(f"{job.salary} {job.description[:800]}")
    sal_fit = job.salary or "Not listed"
    if sal_range and profile.min_salary > 0:
        sal_min, sal_max = sal_range
        if sal_max >= profile.min_salary:
            sal_fit = f"Meets target (${sal_min:,}-${sal_max:,})"
        else:
            sal_fit = f"Below target (${sal_min:,}-${sal_max:,})"

    pref_pts = 5 if (profile.preferred_remote and job.remote) or not profile.preferred_remote else 2
    score = max(5, min(99, skill_pts + sem_pts + role_pts + exp_pts + pref_pts))

    # Missing skills
    user_skills_lower = {_normalize_token(s) for s in profile.skills}
    missing_skills: List[str] = []
    for kw in sorted(COMMON_TECH_KEYWORDS):
        if _normalize_token(kw) not in user_skills_lower and _contains_term(haystack, kw):
            missing_skills.append(kw)
        if len(missing_skills) >= 6:
            break

    evidence = extract_skill_evidence(profile, matched_skills)
    summary = (
        f"Matched {len(matched_skills)} skills"
        + (f" ({', '.join(matched_skills[:4])})" if matched_skills else "")
        + f" | Semantic {int(round(sem_sim * 100))}% | Exp: {exp_fit}"
    )
    return MatchResult(
        score=score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        summary=summary,
        used_llm=False,
        skill_evidence=evidence,
        experience_fit=exp_fit,
        salary_fit=sal_fit,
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
    """Use the configured LLM for deep match analysis, with semantic heuristic fallback."""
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
Salary: {job.salary}
Tags: {', '.join(job.tags)}
Description: {job.description[:2200]}
"""
    try:
        raw = await llm_client.complete(
            prompt=prompt,
            system_prompt="You are an expert technical recruiter. Output strictly valid JSON.",
            json_mode=True,
        )
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
        data = json.loads(cleaned)
        matched = [str(x) for x in data.get("matched_skills", fast.matched_skills)][:10]
        return MatchResult(
            score=max(0, min(100, int(data.get("score", fast.score)))),
            matched_skills=matched,
            missing_skills=[str(x) for x in data.get("missing_skills", fast.missing_skills)][:8],
            summary=str(data.get("summary", fast.summary)),
            tailored_pitch=str(data.get("tailored_pitch", "")),
            used_llm=True,
            skill_evidence=extract_skill_evidence(profile, matched),
            experience_fit=fast.experience_fit,
            salary_fit=fast.salary_fit,
        )
    except Exception:
        return fast
