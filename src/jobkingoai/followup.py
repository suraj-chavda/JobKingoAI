"""Follow-up email drafting and automation for JobKingoAI."""

from __future__ import annotations

from typing import Optional, Tuple

from jobkingoai.database import JobDatabase
from jobkingoai.emailer import send_application_email
from jobkingoai.llm import LLMClient
from jobkingoai.models import ApplicationRecord, CandidateProfile, SMTPConfig
from jobkingoai.resume_gen import sanitize_human_text
from jobkingoai.validator import find_placeholders


async def draft_followup_email(
    profile: CandidateProfile,
    app: ApplicationRecord,
    llm_client: Optional[LLMClient] = None,
) -> Tuple[str, str]:
    """Draft a polite, placeholder-free follow-up subject and body."""
    name = profile.full_name.strip() or "Applicant"
    subject = f"Follow-up: {app.job_title} Application - {name}"
    skills_str = ", ".join(profile.skills[:4]) or "software engineering"

    fallback_body = (
        f"Hi {app.company} Hiring Team,\n\n"
        f"I hope you are doing well. I am following up on my application for the {app.job_title} role "
        f"at {app.company}. With my background in {skills_str}, I remain very interested in contributing to your team.\n\n"
        f"Please let me know if you need any additional details or would like to schedule a brief conversation.\n\n"
        f"Best regards,\n{name}"
        + (f"\n{profile.email}" if profile.email.strip() else "")
        + (f"\n{profile.phone}" if profile.phone.strip() else "")
    )

    if llm_client is None or not llm_client.is_ready():
        return subject, sanitize_human_text(fallback_body)

    prompt = (
        f"Write a concise 80-word plain-text follow-up email for a job application.\n"
        f"Candidate: {name} ({profile.email}), Skills: {skills_str}\n"
        f"Role: {app.job_title} at {app.company}\n"
        f"Rules: No placeholders like [Name] or [Company]. No em dashes. Sign off with {name}."
    )
    try:
        body = await llm_client.complete(
            prompt=prompt,
            system_prompt="You write crisp, natural follow-up emails. Never use placeholders or em dashes.",
        )
        cleaned = sanitize_human_text(body.strip())
        if not cleaned or find_placeholders(cleaned):
            return subject, sanitize_human_text(fallback_body)
        return subject, cleaned
    except Exception:
        return subject, sanitize_human_text(fallback_body)


def send_followup_email(
    smtp_cfg: SMTPConfig,
    app: ApplicationRecord,
    subject: str,
    body: str,
    profile: CandidateProfile,
    db: JobDatabase,
    verify_dns: bool = False,
) -> Tuple[bool, str]:
    """Send a follow-up email (or Dry-Run preview) and record it in SQLite."""
    if not app.apply_email:
        return False, "No recruiter email on record for this application."
    ok, msg = send_application_email(
        smtp_cfg=smtp_cfg,
        to_email=app.apply_email,
        subject=subject,
        body=body,
        attachment_path=None,
        candidate_name=profile.full_name,
        candidate_email=profile.email,
        verify_dns=verify_dns,
    )
    if ok and app.id is not None:
        db.mark_followup_sent(app.id, note=f"Follow-up: {msg}")
    return ok, msg
