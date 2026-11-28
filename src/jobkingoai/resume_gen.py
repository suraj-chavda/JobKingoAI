"""AI Resume & Cover Letter Generator + ATS-Standard PDF Exporter & Resume Parser."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Frame,
    HRFlowable,
    KeepTogether,
    PageTemplate,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from jobkingoai.config import get_resumes_dir
from jobkingoai.llm import LLMClient
from jobkingoai.models import CandidateProfile, JobListing


def sanitize_human_text(text: str) -> str:
    """Remove em/en dashes and smart quotes so output stays clean ASCII/plain prose."""
    if not text:
        return ""
    replacements = {
        "\u2014": " - ",  # em dash
        "\u2013": "-",    # en dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Collapse accidental double spaces around hyphens
    text = re.sub(r" {2,}- {2,}", " - ", text)
    return text


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a .pdf, .md, or .txt resume file."""
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return path.read_text(encoding="utf-8", errors="replace").strip()


async def parse_resume_to_profile(
    resume_text: str,
    llm_client: Optional[LLMClient],
) -> CandidateProfile:
    """Parse raw resume text into a structured CandidateProfile using LLM (or regex fallback)."""
    if llm_client and llm_client.is_ready():
        prompt = f"""Extract candidate profile fields from this resume text.
Return ONLY valid JSON with keys:
- "full_name": string
- "email": string
- "phone": string
- "location": string
- "headline": string
- "summary": string
- "skills": list of strings (max 25)
- "target_roles": list of strings (max 5)
- "experience_years": integer
- "experience_text": string
- "education_text": string
- "projects_text": string
- "certifications_text": string
- "github_url": string
- "linkedin_url": string
- "portfolio_url": string

RESUME TEXT:
{resume_text[:6000]}
"""
        try:
            raw = await llm_client.complete(
                prompt=prompt,
                system_prompt="You are a resume parser. Output strictly valid JSON.",
                json_mode=True,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL)
            data = json.loads(cleaned)
            return CandidateProfile.from_dict(data)
        except Exception:
            pass

    email_match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", resume_text)
    phone_match = re.search(r"(\+?\d[\d\s\-().]{7,}\d)", resume_text)
    gh_match = re.search(r"(?:https?://)?github\.com/[a-zA-Z0-9._-]+", resume_text, flags=re.IGNORECASE)
    li_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[a-zA-Z0-9._-]+", resume_text, flags=re.IGNORECASE)
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]

    # Section-aware markdown parsing for clean offline imports
    sections: dict[str, list[str]] = {}
    cur_sec = "header"
    for raw_ln in resume_text.splitlines():
        s = raw_ln.strip()
        if s.startswith("## "):
            cur_sec = s[3:].strip().upper()
            sections.setdefault(cur_sec, [])
        else:
            sections.setdefault(cur_sec, []).append(raw_ln.rstrip())

    header_lines = [ln.strip() for ln in sections.get("header", []) if ln.strip()]
    full_name = header_lines[0].lstrip("# ").strip() if header_lines else (lines[0][:60] if lines else "Candidate")
    headline = header_lines[1].strip("*_ ") if len(header_lines) > 1 and not ("@" in header_lines[1] or "|" in header_lines[1]) else ""
    location = "Remote"
    for hl in header_lines:
        if "|" in hl and "@" in hl:
            first_seg = hl.split("|")[0].strip()
            if first_seg and "@" not in first_seg and not any(c.isdigit() for c in first_seg):
                location = first_seg
                break

    summary_txt = "\n".join(ln.strip() for ln in sections.get("PROFESSIONAL SUMMARY", []) if ln.strip())
    skills_lines = [ln.strip() for ln in sections.get("SKILLS", []) if ln.strip()]
    skills: List[str] = []
    for sl in skills_lines:
        val = sl.split(":", 1)[-1] if ":" in sl else sl
        val = val.replace("**", "")
        for item in val.split(","):
            tok = item.strip()
            if tok and tok not in skills:
                skills.append(tok)

    exp_txt = "\n".join(sections.get("EXPERIENCE", [])).strip()
    proj_txt = "\n".join(sections.get("PROJECTS", [])).strip()
    edu_txt = "\n".join(sections.get("EDUCATION", [])).strip()
    cert_txt = "\n".join(sections.get("CERTIFICATIONS", [])).strip()

    yrs_match = re.search(r"(\d+)\+?\s*years?\s+of\s+experience", summary_txt or resume_text, flags=re.IGNORECASE)
    exp_years = int(yrs_match.group(1)) if yrs_match else 0

    return CandidateProfile(
        full_name=full_name[:60],
        email=email_match.group(0) if email_match else "",
        phone=phone_match.group(0).strip() if phone_match else "",
        location=location,
        headline=headline,
        experience_years=exp_years,
        skills=skills[:35],
        skills_text="\n".join(skills_lines),
        target_roles=[headline] if headline else [],
        summary=summary_txt or resume_text[:500],
        experience_text=exp_txt or resume_text[:2000],
        projects_text=proj_txt,
        education_text=edu_txt,
        certifications_text=cert_txt,
        github_url=("https://" + gh_match.group(0).lstrip("https://").lstrip("http://")) if gh_match else "",
        linkedin_url=("https://" + li_match.group(0).lstrip("https://").lstrip("http://")) if li_match else "",
    )


def _fallback_resume_markdown(profile: CandidateProfile, job: Optional[JobListing]) -> str:
    clean_li = re.sub(r"^https?://(www\.)?", "", profile.linkedin_url.strip()) if profile.linkedin_url else ""
    clean_gh = re.sub(r"^https?://(www\.)?", "", profile.github_url.strip()) if profile.github_url else ""
    links = " | ".join(
        x
        for x in [
            profile.location,
            profile.phone,
            profile.email,
            clean_li,
            clean_gh,
        ]
        if x
    )
    skills_str = ", ".join(profile.skills) if profile.skills else "Python, FastAPI, React, SQL"
    headline = profile.headline or (job.title if job else "Software Engineer")
    exp_phrase = (
        f"{profile.experience_years}+ years of experience"
        if profile.experience_years > 0
        else "hands-on experience"
    )
    skills_block = (
        profile.skills_text.strip()
        if profile.skills_text.strip()
        else f"**Core:** {skills_str}"
    )
    parts = [
        f"# {profile.full_name or 'Candidate Name'}",
        f"*{headline}*",
        links,
        "",
        "## PROFESSIONAL SUMMARY",
        profile.summary
        or f"{headline} with {exp_phrase} building production software systems.",
        "",
        "## SKILLS",
        skills_block,
        "",
        "## EXPERIENCE",
        profile.experience_text or "- Built and shipped production web applications and backend services.",
    ]
    if profile.projects_text.strip():
        parts.extend(["", "## PROJECTS", profile.projects_text.strip()])
    parts.extend(
        [
            "",
            "## EDUCATION",
            profile.education_text or "- Relevant Degree / Certifications",
        ]
    )
    if profile.certifications_text.strip():
        parts.extend(["", "## CERTIFICATIONS", profile.certifications_text.strip()])
    return sanitize_human_text("\n".join(parts).strip())


async def generate_tailored_resume_markdown(
    profile: CandidateProfile,
    job: Optional[JobListing] = None,
    llm_client: Optional[LLMClient] = None,
) -> str:
    """Generate a tailored, ATS-standard Markdown resume."""
    baseline_md = _fallback_resume_markdown(profile, job)
    if llm_client is None or not llm_client.is_ready():
        return baseline_md

    job_block = (
        f"TARGET JOB:\nTitle: {job.title}\nCompany: {job.company}\n"
        f"Tags: {', '.join(job.tags)}\nDescription: {job.description[:2800]}"
        if job
        else f"TARGET ROLES: {', '.join(profile.target_roles) or profile.headline}"
    )

    skills_input = profile.skills_text.strip() or ", ".join(profile.skills)
    prompt = f"""Create a complete, tailored, ATS-standard resume in Markdown for this candidate.
Follow this exact structure (include ## PROJECTS and ## CERTIFICATIONS whenever provided in the candidate profile):
# FULL NAME
*Role Title*
Location | Phone | Email | LinkedIn | GitHub

## PROFESSIONAL SUMMARY
(3-5 direct, concrete sentences tailored to the target job/role)

## SKILLS
(Preserve all skill categories and skills, prioritizing relevant ones first)

## EXPERIENCE
### Company Name | Date Range
*Role Title | Location*
- Concrete bullet point

## PROJECTS
(Include all provided projects)

## EDUCATION
### Degree | Year
*University*

## CERTIFICATIONS
(Include all provided certifications)

STRICT WRITING RULES:
- Preserve ALL roles, companies, projects, education entries, certifications, and core details from the candidate's primary profile. NEVER omit, drop, or over-summarize existing experience.
- Tailor emphasis, summary, and bullet phrasing to the target job WITHOUT inventing fake companies, projects, or degrees.
- Write in direct, plain engineering language.
- NEVER use em dashes, en dashes, emojis, or AI buzzwords (like delve, spearhead, synergy, testament, landscape, tapestry, leverage).
- Use plain ASCII hyphens (-) only.

CANDIDATE PROFILE:
Name: {profile.full_name}
Email: {profile.email}
Phone: {profile.phone}
Location: {profile.location}
Headline: {profile.headline}
Years Experience: {profile.experience_years}
Skills:
{skills_input}

Summary:
{profile.summary}

Experience:
{profile.experience_text}

Projects:
{profile.projects_text}

Education:
{profile.education_text}

Certifications:
{profile.certifications_text}

Links: GitHub={profile.github_url} | LinkedIn={profile.linkedin_url} | Portfolio={profile.portfolio_url}

{job_block}
"""
    try:
        out = await llm_client.complete(
            prompt=prompt,
            system_prompt="You are a senior technical resume writer. Output complete, clean Markdown only, preserving all candidate history, no em dashes.",
        )
        cleaned = sanitize_human_text(out)
        # Completeness guard: never return a truncated/empty resume if baseline has richer data
        if len(cleaned) < max(200, int(len(baseline_md) * 0.45)) or "## EXPERIENCE" not in cleaned.upper():
            return baseline_md
        return cleaned
    except Exception:
        return baseline_md


async def generate_cover_letter(
    profile: CandidateProfile,
    job: JobListing,
    llm_client: Optional[LLMClient] = None,
) -> str:
    """Generate a concise, human-sounding application email body."""
    company = job.company.strip() or "your"
    title = job.title.strip() or "the open"
    matched = ", ".join(job.matched_skills or profile.skills[:6]) or "software engineering"
    exp_phrase = (
        f"{profile.experience_years}+ years of hands-on experience"
        if profile.experience_years > 0
        else "hands-on experience"
    )
    fallback = (
        f"Hi {company} team,\n\n"
        f"I am applying for the {title} role at {company}. "
        f"I have {exp_phrase} working with {matched}.\n\n"
        f"{profile.summary[:320] if profile.summary else ''}\n\n"
        f"My resume is attached. Happy to connect and walk through my work.\n\n"
        f"Best,\n{profile.full_name or 'Candidate'}\n{profile.email}\n{profile.phone}"
    ).strip()

    if llm_client is None or not llm_client.is_ready():
        return sanitize_human_text(fallback)

    prompt = f"""Write a short, direct job application email (130-180 words) for {job.title} at {job.company}.
Rules:
- Sound like a real engineer writing a concise email, not an AI template.
- NEVER use em dashes, en dashes, emojis, or buzzwords (delve, thrilled, testament, synergy, spearhead).
- Do NOT include a subject line.

CANDIDATE:
Name: {profile.full_name}
Headline: {profile.headline}
Skills: {', '.join(profile.skills)}
Summary: {profile.summary}
Experience: {profile.experience_text[:1200]}

JOB:
Title: {job.title}
Company: {job.company}
Description: {job.description[:2000]}
"""
    try:
        out = await llm_client.complete(
            prompt=prompt,
            system_prompt="Write direct, plain human emails. Never use em dashes or AI clichés.",
        )
        return sanitize_human_text(out)
    except Exception:
        return sanitize_human_text(fallback)


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_")
    return slug[:40] or "resume"


def _inline_md_to_rml(text: str) -> str:
    """Escape XML entities and convert **bold** / *italic* / `code` to ReportLab RML."""
    escaped = escape(sanitize_human_text(text))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", escaped)
    return escaped


def _split_pair(line: str) -> Tuple[str, str]:
    if "|" in line:
        left, right = line.split("|", 1)
        return left.strip(), right.strip()
    return line.strip(), ""


def export_markdown_to_pdf(markdown_text: str, output_path: Path) -> Path:
    """Render Markdown resume into a clean, ATS-standard PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_text = sanitize_human_text(markdown_text)

    margin_x = 0.55 * inch
    margin_y = 0.48 * inch
    avail_width = LETTER[0] - 2 * margin_x
    avail_height = LETTER[1] - 2 * margin_y

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_y,
        bottomMargin=margin_y,
    )
    # Zero-padding Frame ensures Paragraph, Table, and HRFlowable share exact left/right edges
    frame = Frame(
        margin_x,
        margin_y,
        avail_width,
        avail_height,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="normal",
    )
    doc.addPageTemplates([PageTemplate(id="resume", frames=[frame])])

    name_style = ParagraphStyle(
        "ATS_Name",
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=19,
        textColor=colors.black,
        alignment=TA_CENTER,
        spaceAfter=1.5,
    )
    subtitle_style = ParagraphStyle(
        "ATS_Subtitle",
        fontName="Helvetica-Oblique",
        fontSize=10,
        leading=12.5,
        textColor=colors.HexColor("#374151"),
        alignment=TA_CENTER,
        spaceAfter=2,
    )
    contact_style = ParagraphStyle(
        "ATS_Contact",
        fontName="Helvetica",
        fontSize=8.8,
        leading=11.5,
        textColor=colors.HexColor("#1F2937"),
        alignment=TA_CENTER,
        spaceAfter=4,
    )
    section_style = ParagraphStyle(
        "ATS_Section",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=12.5,
        textColor=colors.black,
        alignment=TA_LEFT,
        spaceBefore=8,
        spaceAfter=1.5,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "ATS_Body",
        fontName="Helvetica",
        fontSize=9.2,
        leading=12.4,
        textColor=colors.HexColor("#111827"),
        alignment=TA_JUSTIFY,
        spaceAfter=2.5,
    )
    bullet_style = ParagraphStyle(
        "ATS_Bullet",
        fontName="Helvetica",
        fontSize=9.2,
        leading=12.2,
        textColor=colors.HexColor("#111827"),
        alignment=TA_LEFT,
        leftIndent=9,
        firstLineIndent=-9,
        spaceAfter=1.8,
    )
    row_left_bold = ParagraphStyle(
        "ATS_RowLeftBold",
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=11.5,
        textColor=colors.black,
        alignment=TA_LEFT,
    )
    row_left_italic = ParagraphStyle(
        "ATS_RowLeftItalic",
        fontName="Helvetica-Oblique",
        fontSize=9.0,
        leading=11.2,
        textColor=colors.HexColor("#374151"),
        alignment=TA_LEFT,
    )
    row_right_reg = ParagraphStyle(
        "ATS_RowRightReg",
        fontName="Helvetica",
        fontSize=9.0,
        leading=11.5,
        textColor=colors.HexColor("#374151"),
        alignment=TA_RIGHT,
    )
    row_right_italic = ParagraphStyle(
        "ATS_RowRightItalic",
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=11.2,
        textColor=colors.HexColor("#374151"),
        alignment=TA_RIGHT,
    )
    skill_cat_style = ParagraphStyle(
        "ATS_SkillCat",
        fontName="Helvetica-Bold",
        fontSize=9.2,
        leading=12.2,
        textColor=colors.black,
        alignment=TA_LEFT,
    )
    skill_val_style = ParagraphStyle(
        "ATS_SkillVal",
        fontName="Helvetica",
        fontSize=9.2,
        leading=12.2,
        textColor=colors.HexColor("#111827"),
        alignment=TA_LEFT,
    )

    lines = [ln.rstrip() for ln in markdown_text.splitlines()]
    story: List[object] = []
    skill_rows: List[List[Paragraph]] = []
    in_skills = False
    header_stage = 0  # 0=before name, 1=expect subtitle, 2=expect contact

    def flush_skills() -> None:
        nonlocal skill_rows
        if not skill_rows:
            return
        tbl = Table(skill_rows, colWidths=[1.05 * inch, avail_width - 1.05 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ]
            )
        )
        story.append(tbl)
        skill_rows = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        if line.startswith("# "):
            flush_skills()
            in_skills = False
            name_txt = line[2:].strip().upper()
            story.append(Paragraph(escape(name_txt), name_style))
            header_stage = 1
            i += 1
            continue

        if header_stage == 1 and not line.startswith("##"):
            clean_sub = line.strip("*_ ")
            story.append(Paragraph(escape(clean_sub), subtitle_style))
            header_stage = 2
            i += 1
            continue

        if header_stage == 2 and not line.startswith("##"):
            story.append(Paragraph(_inline_md_to_rml(line), contact_style))
            story.append(HRFlowable(width="100%", thickness=1.0, color=colors.black, spaceBefore=2, spaceAfter=4))
            header_stage = 0
            i += 1
            continue

        header_stage = 0

        if line.startswith("## "):
            flush_skills()
            heading = line[3:].strip().upper()
            in_skills = "SKILL" in heading
            story.append(Paragraph(escape(heading), section_style))
            story.append(HRFlowable(width="100%", thickness=0.75, color=colors.black, spaceBefore=0, spaceAfter=4))
            i += 1
            continue

        if line.startswith("### "):
            flush_skills()
            in_skills = False
            left_top, right_top = _split_pair(line[4:].strip())
            rows = [
                [
                    Paragraph(_inline_md_to_rml(left_top), row_left_bold),
                    Paragraph(_inline_md_to_rml(right_top), row_right_reg),
                ]
            ]
            # Check if next non-empty line is an italic subheader (*Role | Location*)
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("*") and not lines[i + 1].strip().startswith("**"):
                sub_raw = lines[i + 1].strip().strip("*")
                left_sub, right_sub = _split_pair(sub_raw)
                rows.append(
                    [
                        Paragraph(escape(left_sub), row_left_italic),
                        Paragraph(escape(right_sub), row_right_italic),
                    ]
                )
                i += 1

            tbl = Table(rows, colWidths=[avail_width * 0.72, avail_width * 0.28])
            style_cmds = [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, 0), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 0.5),
            ]
            if len(rows) > 1:
                style_cmds.extend(
                    [
                        ("TOPPADDING", (0, 1), (-1, -1), 0.5),
                        ("BOTTOMPADDING", (0, 1), (-1, -1), 2),
                    ]
                )
            tbl.setStyle(TableStyle(style_cmds))
            story.append(KeepTogether([tbl]))
            i += 1
            continue

        if in_skills and line.startswith("**") and ":" in line:
            clean = line.lstrip("- ").strip()
            cat, _, val = clean.partition(":")
            cat = cat.replace("**", "").strip()
            val = val.replace("**", "").strip()
            skill_rows.append(
                [
                    Paragraph(escape(cat), skill_cat_style),
                    Paragraph(_inline_md_to_rml(val), skill_val_style),
                ]
            )
            i += 1
            continue

        if line.startswith("- ") or line.startswith("* "):
            flush_skills()
            bullet_txt = line[2:].strip()
            story.append(Paragraph(f"&bull; {_inline_md_to_rml(bullet_txt)}", bullet_style))
            i += 1
            continue

        flush_skills()
        story.append(Paragraph(_inline_md_to_rml(line), body_style))
        i += 1

    flush_skills()
    doc.build(story)
    return output_path


def save_resume_bundle(
    markdown_text: str,
    candidate_name: str,
    company: str = "general",
    role: str = "resume",
) -> Path:
    """Save both .md and .pdf versions in the resumes directory and return the PDF path."""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    cand_slug = _safe_slug(candidate_name)
    comp_slug = _safe_slug(company)
    role_slug = _safe_slug(role)
    if comp_slug == "general" and role_slug == "resume":
        stem = f"{cand_slug}_General_Resume_{ts}"
    else:
        stem = f"{cand_slug}_{comp_slug}_{role_slug}_{ts}"
    resumes_dir = get_resumes_dir()
    md_path = resumes_dir / f"{stem}.md"
    pdf_path = resumes_dir / f"{stem}.pdf"
    clean_md = sanitize_human_text(markdown_text)
    md_path.write_text(clean_md, encoding="utf-8")
    return export_markdown_to_pdf(clean_md, pdf_path)
