"""Interview preparation assistant for JobKingoAI."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from jobkingoai.llm import LLMClient
from jobkingoai.models import CandidateProfile, JobListing


def _heuristic_prep(profile: CandidateProfile, job: JobListing) -> Dict[str, Any]:
    matched = job.matched_skills[:4] or profile.skills[:4] or ["Python", "APIs"]
    missing = job.missing_skills[:3]
    tech_qs = [
        f"Walk me through a production project where you used {sk} and what tradeoffs you made."
        for sk in matched[:3]
    ]
    if missing:
        tech_qs.append(
            f"This role mentions {', '.join(missing)}. How would you ramp up quickly on those in your first 30 days?"
        )
    else:
        tech_qs.append(f"How would you design and scale the core backend for {job.company}?")

    behavioral_qs = [
        "Tell me about a time you debugged a tough production issue under time pressure (STAR format).",
        "Describe a disagreement on technical architecture and how you resolved it.",
        "Tell me about a feature you shipped end-to-end and how you measured its impact.",
    ]
    design_prompt = (
        f"Design a scalable, fault-tolerant service for {job.title} at {job.company} "
        f"using {', '.join(matched[:3])} with observability and rate limiting."
    )
    pitch = (
        f"I am {profile.full_name or 'an engineer'}, a {profile.headline or 'software engineer'} "
        f"with {profile.experience_years or 1}+ years of experience in {', '.join(matched[:4])}, "
        f"focused on shipping reliable systems for teams like {job.company}."
    )
    checklist = [
        f"Review {job.company}'s product, recent news, and tech stack.",
        "Prepare 2 concise stories using Situation, Task, Action, Result.",
        "Prepare 3 thoughtful questions for the interviewer about team roadmap and engineering culture.",
    ]
    return {
        "pitch": pitch,
        "technical_questions": tech_qs,
        "behavioral_questions": behavioral_qs,
        "system_design_prompt": design_prompt,
        "checklist": checklist,
        "used_llm": False,
    }


async def generate_interview_prep(
    profile: CandidateProfile,
    job: JobListing,
    llm_client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Generate role-specific interview prep questions, pitch, and system design prompt."""
    fallback = _heuristic_prep(profile, job)
    if llm_client is None or not llm_client.is_ready():
        return fallback

    prompt = f"""Create a practical, tailored interview preparation kit for this candidate and job.
Return ONLY valid JSON with keys:
- "pitch": concise 2-sentence self-introduction tailored to {job.company}
- "technical_questions": array of 4-5 specific technical questions
- "behavioral_questions": array of 3 STAR-method behavioral questions
- "system_design_prompt": 1 relevant architecture/system design question
- "checklist": array of 3 concrete prep actions

CANDIDATE:
Name: {profile.full_name}
Headline: {profile.headline}
Experience: {profile.experience_years} years
Skills: {', '.join(profile.skills)}

JOB:
Title: {job.title}
Company: {job.company}
Matched Skills: {', '.join(job.matched_skills)}
Missing Skills: {', '.join(job.missing_skills)}
Description: {job.description[:1800]}
"""
    try:
        raw = await llm_client.complete(
            prompt=prompt,
            system_prompt="You are a senior engineering interviewer. Output strictly valid JSON, no em dashes.",
            json_mode=True,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL)
        data = json.loads(cleaned)
        return {
            "pitch": str(data.get("pitch", fallback["pitch"])),
            "technical_questions": [str(q) for q in data.get("technical_questions", fallback["technical_questions"])][:6],
            "behavioral_questions": [str(q) for q in data.get("behavioral_questions", fallback["behavioral_questions"])][:4],
            "system_design_prompt": str(data.get("system_design_prompt", fallback["system_design_prompt"])),
            "checklist": [str(c) for c in data.get("checklist", fallback["checklist"])][:5],
            "used_llm": True,
        }
    except Exception:
        return fallback
