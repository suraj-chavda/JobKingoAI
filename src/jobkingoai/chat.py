"""Chat-first natural language router and conversational AI agent for JobKingoAI CLI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from jobkingoai.llm import LLMClient
from jobkingoai.models import CandidateProfile, JobListing

EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")


@dataclass
class ChatAction:
    """Resolved action and conversational response from a user's chat message."""

    action: str  # for_me, search, jobs, view, validate, resume, apply, bulk, custom_apply, tracker, profile, keys, smtp, history, clear, help, reply
    arg: str = ""
    reply: str = ""
    profile_updates: Dict[str, Any] = field(default_factory=dict)
    suggestions: List[str] = field(default_factory=list)
    custom_email: str = ""
    custom_context: str = ""


def _extract_numbers(text: str) -> str:
    nums = re.findall(r"\b\d+\b", text)
    return ",".join(nums)


def _rule_based_intent(text: str) -> Optional[ChatAction]:
    low = text.lower().strip()
    nums = _extract_numbers(low)

    # Existing email / custom recipient apply (e.g. "this is the existing mail hr@acme.ai, manage resume and send")
    email_match = EMAIL_RE.search(text)
    if email_match and any(
        p in low for p in ("mail", "email", "resume", "cv", "send", "apply", "tailor", "existing")
    ):
        return ChatAction(
            action="custom_apply",
            arg=email_match.group(0),
            custom_email=email_match.group(0),
            custom_context=text.strip(),
        )

    # Bulk / apply all
    if any(p in low for p in ("apply all", "apply to all", "all jobs", "all the jobs", "bulk apply", "apply top")):
        return ChatAction(action="bulk", arg=nums or "top")

    # Single apply
    if any(p in low for p in ("apply", "send mail", "send email", "mail this")):
        first_num = nums.split(",")[0] if nums else ("1" if "this" in low else "")
        if first_num:
            return ChatAction(action="apply", arg=first_num)

    # Validate
    if any(p in low for p in ("validate", "rubric", "check job", "check #")):
        return ChatAction(action="validate", arg=nums.split(",")[0] if nums else "")

    # Resume generation
    if ("resume" in low or "cv" in low) and any(
        p in low for p in ("generate", "build", "create", "make", "pdf", "import", "parse", "upload")
    ):
        if any(p in low for p in ("import", "parse", "upload")):
            return ChatAction(action="profile")
        return ChatAction(action="resume", arg=nums.split(",")[0] if nums else "")

    # Tracker / pipeline / analytics / interview / followup / web
    if any(p in low for p in ("tracker", "my applications", "applied jobs", "application status")):
        return ChatAction(action="tracker")
    if "pipeline" in low:
        return ChatAction(action="pipeline")
    if "analytics" in low or "stats" in low or "conversion" in low:
        return ChatAction(action="analytics")
    if "interview" in low and nums:
        return ChatAction(action="interview", arg=nums.split(",")[0])
    if "follow up" in low or "followup" in low or "follow-up" in low:
        return ChatAction(action="followup")
    if any(p in low for p in ("open web", "web dashboard", "launch dashboard", "start web")):
        return ChatAction(action="web")

    # Setup: keys / smtp / profile
    if any(p in low for p in ("api key", "llm key", "gemini key", "openai key", "setup key", "add key", "setup ai")):
        return ChatAction(action="keys")
    if any(p in low for p in ("smtp", "email setup", "mail setup", "app password", "dry run", "dry-run")):
        return ChatAction(action="smtp")
    if any(p in low for p in ("edit profile", "setup profile", "open profile", "fill details")):
        return ChatAction(action="profile")

    # View specific job
    if any(p in low for p in ("view", "inspect", "show job", "details")) and nums:
        return ChatAction(action="view", arg=nums.split(",")[0])

    # Jobs for me / list jobs
    if any(p in low for p in ("for me", "list jobs", "list out jobs", "show jobs", "latest jobs")):
        return ChatAction(action="for_me")

    # Search with specific keyword (e.g. "find python jobs", "search fastapi roles")
    m = re.search(r"(?:search|find|get|fetch|look for)\s+(.+?)(?:\s+jobs?|\s+roles?|\s+vacancies)?$", low)
    if m:
        query = m.group(1).strip()
        if query and query not in ("me", "for me", "jobs", "roles"):
            return ChatAction(action="search", arg=query)
        return ChatAction(action="for_me")

    return None


def _build_profile_snapshot(profile: Optional[CandidateProfile]) -> Dict[str, Any]:
    if not profile:
        return {"status": "missing"}
    missing: List[str] = []
    if not profile.full_name.strip():
        missing.append("full_name")
    if not profile.email.strip():
        missing.append("email")
    if len(profile.skills) < 3:
        missing.append("skills (need at least 3)")
    if not (profile.phone.strip() or profile.linkedin_url.strip() or profile.github_url.strip()):
        missing.append("phone or LinkedIn/GitHub")
    if not (profile.summary.strip() or profile.experience_text.strip()):
        missing.append("summary or experience_text")

    return {
        "full_name": profile.full_name,
        "email": profile.email,
        "phone": profile.phone,
        "location": profile.location,
        "headline": profile.headline,
        "experience_years": profile.experience_years,
        "skills": profile.skills,
        "target_roles": profile.target_roles,
        "github_url": profile.github_url,
        "linkedin_url": profile.linkedin_url,
        "missing_fields": missing,
    }


def _build_jobs_snapshot(jobs: Optional[List[JobListing]]) -> List[Dict[str, Any]]:
    if not jobs:
        return []
    return [
        {
            "num": idx,
            "title": j.title,
            "company": j.company,
            "match_score": j.match_score,
            "apply_email": j.apply_email,
            "location": j.location,
        }
        for idx, j in enumerate(jobs[:12], start=1)
    ]


def _setup_instructions(llm_client: Optional[LLMClient]) -> str:
    prov = llm_client.config.llm.provider if llm_client else "openai"
    return (
        f"AI chat is not active yet because no API key is configured for '{prov}'.\n"
        "How to set up AI right now:\n"
        "  1. Type /keys to choose a provider (openai, gemini, anthropic, groq, openrouter, ollama, or custom) and enter your API key.\n"
        "  2. Or use free local AI with Ollama: select 'ollama' in /keys (no API key needed).\n"
        "  3. Or set an environment variable (OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY) and restart.\n"
        "Meanwhile, you can still run commands directly: /profile, /for-me, /search <role>, /jobs, /apply <#>, /bulk top, or /help."
    )


async def route_chat_message(
    text: str,
    llm_client: Optional[LLMClient] = None,
    profile: Optional[CandidateProfile] = None,
    jobs: Optional[List[JobListing]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> ChatAction:
    """Route a natural-language chat message to a JobKingoAI action or conversational AI reply."""
    fast = _rule_based_intent(text)
    if fast is not None:
        return fast

    if llm_client and llm_client.is_ready():
        profile_json = json.dumps(_build_profile_snapshot(profile), ensure_ascii=False)
        jobs_json = json.dumps(_build_jobs_snapshot(jobs), ensure_ascii=False)
        system_prompt = (
            "You are JobKingoAI, a smart, friendly, proactive AI career & job-search assistant in a CLI.\n"
            "You help the user find jobs, update their profile, tailor ATS-standard resumes, prepare & review emails "
            "(never using placeholders), and get interview-ready.\n\n"
            "Return ONLY valid JSON with keys:\n"
            '- "action": one of ["for_me", "search", "jobs", "view", "validate", "resume", "apply", "bulk", "custom_apply", "tracker", "profile", "keys", "smtp", "history", "clear", "help", "reply"]\n'
            '- "arg": string (search query, job number like "1", "1,2,3"/"top" for bulk, or email for custom_apply)\n'
            '- "custom_email": string (only if action is "custom_apply" and user gave a target email)\n'
            '- "custom_context": string (only if action is "custom_apply", summarizing the role/company/JD)\n'
            '- "reply": natural, helpful, concise plain-English response (no em dashes, no buzzwords). '
            "Ask clarifying questions if key profile details are missing, and answer career/interview questions directly.\n"
            '- "profile_updates": object with any user details newly shared in this message '
            '(allowed keys: "full_name", "email", "phone", "location", "headline", "experience_years", '
            '"skills_add", "skills", "target_roles", "github_url", "linkedin_url", "summary"). Omit or {} if none.\n'
            '- "suggestions": array of 0-2 short suggested next steps or commands (e.g. "Run /for-me to find matching jobs").\n\n'
            f"CURRENT PROFILE: {profile_json}\n"
            f"LOADED JOBS (top 12): {jobs_json}"
        )
        conv_history = [
            {"role": m["role"], "content": m["content"]}
            for m in (history or [])[-12:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        try:
            raw = await llm_client.complete(
                prompt=text,
                system_prompt=system_prompt,
                json_mode=True,
                messages=conv_history,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL)
            data = json.loads(cleaned)
            updates = data.get("profile_updates")
            if not isinstance(updates, dict):
                updates = {}
            suggestions = data.get("suggestions")
            if not isinstance(suggestions, list):
                suggestions = []
            return ChatAction(
                action=str(data.get("action", "reply")),
                arg=str(data.get("arg", "")),
                reply=str(data.get("reply", "")),
                profile_updates=updates,
                suggestions=[str(s) for s in suggestions if s],
                custom_email=str(data.get("custom_email", "")),
                custom_context=str(data.get("custom_context", "")),
            )
        except Exception as exc:
            return ChatAction(
                action="reply",
                reply=(
                    f"AI request failed ({exc}). Check your /keys configuration or network connection, "
                    "or use direct commands like /for-me, /search <role>, /apply <#>, or /help."
                ),
            )

    return ChatAction(
        action="reply",
        reply=_setup_instructions(llm_client),
    )
