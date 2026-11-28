"""Pre-send Rule Validation Engine for JobKingoAI applications."""

from __future__ import annotations

import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from jobkingoai.models import CandidateProfile, JobListing

EMAIL_SYNTAX_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
DISPOSABLE_EMAIL_DOMAINS = {
    "mailinator.com",
    "tempmail.com",
    "10minutemail.com",
    "guerrillamail.com",
    "yopmail.com",
    "trashmail.com",
}

AI_CLICHE_PATTERNS: List[str] = [
    r"\bdelve\b",
    r"\btapestry\b",
    r"\bsynergy\b",
    r"\btestament\b",
    r"\bspearhead(?:ed|ing)?\b",
    r"\bleverage\b",
    r"\bever-evolving\b",
    r"\bgame-?changer\b",
    r"\bthrilled to apply\b",
    r"\bkeen interest\b",
    r"\besteemed organization\b",
    r"\bcutting-edge landscape\b",
    r"\bpassion for excellence\b",
]

PLACEHOLDER_PATTERNS: List[str] = [
    r"\bcandidate name\b",
    r"\[(?:your|candidate|my)\s+[^\]]+\]",
    r"\[(?:company|company name|role|job title|position|email|phone|date|insert[^\]]*)\]",
    r"<(?:your|candidate|company|role|job title|email|phone)[^>]*>",
    r"\{\{[^}]+\}\}",
    r"\btodo\b",
    r"\btbd\b",
    r"lorem ipsum",
    r"your_email@",
    r"\byou@example\.com\b",
]


def find_placeholders(text: str) -> List[str]:
    """Return any unresolved template placeholders found in text."""
    if not text:
        return []
    found: List[str] = []
    for pat in PLACEHOLDER_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            token = m.group(0).strip()
            if token and token not in found:
                found.append(token)
    return found

BLOCKED_EMAIL_PREFIXES = (
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
    "mailer-daemon",
    "postmaster",
    "bounce",
)


def verify_recruiter_email(email: str, check_dns: bool = False) -> Tuple[bool, str]:
    """Verify recruiter/company email syntax, prefix, domain, and optional DNS resolution."""
    cleaned = email.strip().lower()
    if not cleaned or not EMAIL_SYNTAX_RE.match(cleaned):
        return False, "Invalid email address syntax."
    local, _, domain = cleaned.partition("@")
    if any(local.startswith(p) for p in BLOCKED_EMAIL_PREFIXES):
        return False, f"Blocked non-reply mailbox prefix '{local}'."
    if domain in DISPOSABLE_EMAIL_DOMAINS:
        return False, f"Disposable email domain '{domain}' is not allowed."
    if check_dns:
        try:
            socket.getaddrinfo(domain, 25, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return False, f"Email domain '{domain}' does not resolve in DNS."
        except OSError:
            pass
    return True, f"Verified recruiter email ({cleaned})."


@dataclass
class RuleCheck:
    """Single rule evaluation in the pre-send rubric."""

    name: str
    status: str  # PASS, WARN, FAIL
    points: int
    max_points: int
    detail: str
    critical: bool = False


@dataclass
class ValidationReport:
    """Aggregated pre-send validation rubric report."""

    total_score: int
    passed: bool
    checks: List[RuleCheck] = field(default_factory=list)
    missing_details: List[str] = field(default_factory=list)


def validate_application(
    profile: CandidateProfile,
    job: JobListing,
    resume_md: str,
    cover_letter: str,
    subject: str,
    to_email: str,
    pdf_path: Optional[Path] = None,
    min_match_score: int = 60,
    min_pass_score: int = 75,
) -> ValidationReport:
    """Evaluate an application against the 5-part interview-readiness rubric."""
    checks: List[RuleCheck] = []
    missing_details: List[str] = []

    # 1. Profile & Resume Completeness (20 pts)
    prof_missing: List[str] = []
    if not profile.full_name.strip():
        prof_missing.append("full_name")
    if not profile.email.strip():
        prof_missing.append("email")
    if not (profile.phone.strip() or profile.linkedin_url.strip() or profile.github_url.strip()):
        prof_missing.append("phone or LinkedIn/GitHub")
    if len(profile.skills) < 3:
        prof_missing.append("at least 3 skills")
    if not (profile.summary.strip() or profile.experience_text.strip()):
        prof_missing.append("summary/experience")

    resume_lower = resume_md.lower()
    placeholders_found = find_placeholders(f"{subject}\n{cover_letter}\n{resume_md}")
    if prof_missing or placeholders_found:
        missing_details.extend(prof_missing)
        detail = (
            f"Missing: {', '.join(prof_missing)}" if prof_missing else ""
        ) + (
            f" | Placeholders: {', '.join(placeholders_found)}" if placeholders_found else ""
        )
        checks.append(
            RuleCheck(
                name="Resume & Profile Completeness",
                status="FAIL" if (not profile.full_name.strip() or placeholders_found) else "WARN",
                points=max(0, 20 - 5 * len(prof_missing) - 10 * len(placeholders_found)),
                max_points=20,
                detail=detail.strip(" |"),
                critical=bool(not profile.full_name.strip() or placeholders_found),
            )
        )
    else:
        checks.append(
            RuleCheck(
                name="Resume & Profile Completeness",
                status="PASS",
                points=20,
                max_points=20,
                detail="All required contact, skills, and summary fields present.",
            )
        )

    # 2. Company & Role Alignment + Email Validity (20 pts)
    cover_lower = cover_letter.lower()
    company_hit = job.company.lower().strip() in cover_lower if job.company.strip() else False
    role_tokens = [t.lower() for t in job.title.split() if len(t) > 2]
    role_hit = any(t in cover_lower for t in role_tokens) if role_tokens else False

    email_clean = to_email.strip().lower()
    email_ok, email_reason = verify_recruiter_email(email_clean, check_dns=False)

    align_pts = 0
    align_notes: List[str] = []
    if email_ok:
        align_pts += 8
    else:
        align_notes.append(email_reason)
    if company_hit:
        align_pts += 6
    else:
        align_notes.append(f"Email does not mention '{job.company}'")
    if role_hit and subject.strip():
        align_pts += 6
    else:
        align_notes.append("Email/subject does not reference target role")

    checks.append(
        RuleCheck(
            name="Company & Role Alignment",
            status="PASS" if align_pts == 20 else ("FAIL" if not email_ok or not company_hit else "WARN"),
            points=align_pts,
            max_points=20,
            detail="; ".join(align_notes) if align_notes else f"Targets {job.company} ({job.title}) cleanly.",
            critical=(not email_ok),
        )
    )

    # 3. Skills & Requirement Match Rubric (25 pts)
    matched_in_resume = [s for s in job.matched_skills if s.lower() in resume_lower]
    if job.match_score >= min_match_score and (len(matched_in_resume) >= 1 or not job.matched_skills):
        skill_pts = 25 if job.match_score >= 75 else 20
        checks.append(
            RuleCheck(
                name="Skills & Requirement Match",
                status="PASS",
                points=skill_pts,
                max_points=25,
                detail=f"Match {job.match_score}% (threshold {min_match_score}%). Verified {len(matched_in_resume)} matched skills in resume.",
            )
        )
    else:
        missing_details.extend(job.missing_skills[:4])
        checks.append(
            RuleCheck(
                name="Skills & Requirement Match",
                status="FAIL",
                points=max(0, int(job.match_score / 4)),
                max_points=25,
                detail=f"Match {job.match_score}% < {min_match_score}% or missing key skills ({', '.join(job.missing_skills[:3])}).",
                critical=(job.match_score < min_match_score),
            )
        )

    # 4. Anti-AI / Human Tone Check (20 pts)
    combined = f"{subject}\n{cover_letter}\n{resume_md}"
    has_dashes = ("\u2014" in combined) or ("\u2013" in combined)
    cliches = [pat for pat in AI_CLICHE_PATTERNS if re.search(pat, combined, flags=re.IGNORECASE)]
    word_count = len(cover_letter.split())
    length_ok = 40 <= word_count <= 260

    tone_pts = 20
    tone_issues: List[str] = []
    if has_dashes:
        tone_pts -= 10
        tone_issues.append("Contains em/en dashes")
    if cliches:
        tone_pts -= min(10, 5 * len(cliches))
        tone_issues.append(f"AI phrases detected ({len(cliches)})")
    if not length_ok:
        tone_pts -= 5
        tone_issues.append(f"Email length {word_count} words (aim for 40-260)")

    checks.append(
        RuleCheck(
            name="Human Tone & Anti-AI Check",
            status="PASS" if tone_pts == 20 else ("FAIL" if has_dashes or cliches else "WARN"),
            points=max(0, tone_pts),
            max_points=20,
            detail="; ".join(tone_issues) if tone_issues else f"Natural, concise human tone ({word_count} words, no AI markers).",
            critical=(has_dashes or bool(cliches)),
        )
    )

    # 5. Attachment & Consistency Check (15 pts)
    if pdf_path is not None:
        if pdf_path.exists() and pdf_path.stat().st_size > 500:
            checks.append(
                RuleCheck(
                    name="PDF Attachment Ready",
                    status="PASS",
                    points=15,
                    max_points=15,
                    detail=f"Verified PDF ({pdf_path.name}, {pdf_path.stat().st_size} bytes).",
                )
            )
        else:
            checks.append(
                RuleCheck(
                    name="PDF Attachment Ready",
                    status="FAIL",
                    points=0,
                    max_points=15,
                    detail="Tailored PDF resume is missing or empty.",
                    critical=True,
                )
            )
    else:
        checks.append(
            RuleCheck(
                name="PDF Attachment Ready",
                status="PASS",
                points=15,
                max_points=15,
                detail="Text-only check passed (PDF will be generated on send).",
            )
        )

    total_score = sum(c.points for c in checks)
    has_critical = any(c.critical for c in checks)
    passed = (total_score >= min_pass_score) and (not has_critical)

    return ValidationReport(
        total_score=total_score,
        passed=passed,
        checks=checks,
        missing_details=missing_details,
    )
