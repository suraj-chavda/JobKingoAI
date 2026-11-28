"""Chat-first natural language router for JobKingoAI CLI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from jobkingoai.llm import LLMClient


@dataclass
class ChatAction:
    """Resolved action from a user's natural-language chat message."""

    action: str  # for_me, search, jobs, view, validate, resume, apply, bulk, tracker, profile, keys, smtp, help, reply
    arg: str = ""
    reply: str = ""


def _extract_numbers(text: str) -> str:
    nums = re.findall(r"\b\d+\b", text)
    return ",".join(nums)


def _rule_based_intent(text: str) -> Optional[ChatAction]:
    low = text.lower().strip()
    nums = _extract_numbers(low)

    # Bulk / apply all
    if any(p in low for p in ("apply all", "apply to all", "all jobs", "all the jobs", "bulk apply", "apply top")):
        return ChatAction(action="bulk", arg=nums or "top")

    # Single apply
    if any(p in low for p in ("apply", "send mail", "send email", "mail this")):
        first_num = nums.split(",")[0] if nums else ("1" if "this" in low else "")
        return ChatAction(action="apply", arg=first_num)

    # Validate
    if any(p in low for p in ("validate", "rubric", "check job", "check #")):
        return ChatAction(action="validate", arg=nums.split(",")[0] if nums else "")

    # Resume generation
    if "resume" in low or "cv" in low:
        if any(p in low for p in ("import", "parse", "upload")):
            return ChatAction(action="profile")
        return ChatAction(action="resume", arg=nums.split(",")[0] if nums else "")

    # Tracker
    if any(p in low for p in ("tracker", "my applications", "applied jobs", "application status")):
        return ChatAction(action="tracker")

    # Setup: keys / smtp / profile
    if any(p in low for p in ("api key", "llm key", "gemini key", "openai key", "setup key", "add key")):
        return ChatAction(action="keys")
    if any(p in low for p in ("smtp", "email setup", "mail setup", "app password", "dry run", "dry-run")):
        return ChatAction(action="smtp")
    if any(p in low for p in ("my profile", "edit profile", "setup profile", "fill details", "update details")):
        return ChatAction(action="profile")

    # View specific job
    if any(p in low for p in ("view", "inspect", "show job", "details")) and nums:
        return ChatAction(action="view", arg=nums.split(",")[0])

    # Jobs for me / list jobs
    if any(p in low for p in ("for me", "my skills", "my profile", "list jobs", "list out jobs", "show jobs", "latest jobs")):
        return ChatAction(action="for_me")

    # Search with specific keyword (e.g. "find python jobs", "search fastapi roles")
    m = re.search(r"(?:search|find|get|fetch|look for)\s+(.+?)(?:\s+jobs?|\s+roles?|\s+vacancies)?$", low)
    if m:
        query = m.group(1).strip()
        if query and query not in ("me", "for me", "jobs", "roles"):
            return ChatAction(action="search", arg=query)
        return ChatAction(action="for_me")

    return None


async def route_chat_message(
    text: str,
    llm_client: Optional[LLMClient] = None,
) -> ChatAction:
    """Route a natural-language chat message to a JobKingoAI module action."""
    fast = _rule_based_intent(text)
    if fast is not None:
        return fast

    if llm_client and llm_client.is_ready():
        prompt = f"""Map this user chat message to one JobKingoAI action.
Return ONLY valid JSON with keys:
- "action": one of ["for_me", "search", "jobs", "view", "validate", "resume", "apply", "bulk", "tracker", "profile", "keys", "smtp", "help", "reply"]
- "arg": string (search query, job number like "1", or "1,2,3"/"top" for bulk)
- "reply": short direct plain-English response if action is "reply" (no em dashes, no buzzwords)

USER MESSAGE:
{text}
"""
        try:
            raw = await llm_client.complete(
                prompt=prompt,
                system_prompt="You are JobKingoAI's CLI chat router. Output strictly valid JSON.",
                json_mode=True,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL)
            data = json.loads(cleaned)
            return ChatAction(
                action=str(data.get("action", "reply")),
                arg=str(data.get("arg", "")),
                reply=str(data.get("reply", "")),
            )
        except Exception:
            pass

    return ChatAction(
        action="reply",
        reply="Try saying 'find jobs for me', 'search python', 'apply 1', 'apply all jobs', or type /help.",
    )
