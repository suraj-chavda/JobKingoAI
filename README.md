<p align="center">
  <img src="assets/banner.svg" alt="JobKingoAI - Chat-First AI Job Search, Resume Generator & Auto-Apply CLI" width="100%" />
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows%20CMD-22D3EE?style=for-the-badge" alt="Cross-Platform">
  <img src="https://img.shields.io/badge/LLM-BYOK%20%7C%20Ollama%20Local-8B5CF6?style=for-the-badge" alt="BYOK LLM Support">
</p>

<p align="center">
  <strong>JobKingoAI</strong> is an open-source, chat-first AI job search CLI that scrapes live jobs matched to your profile, scores every role (0–100%), generates ATS-friendly IIT-style black-and-white PDF resumes, validates every application against a 100-point rubric, and emails companies directly via SMTP.
</p>

---

## What Is JobKingoAI?

**JobKingoAI** is a terminal-native, Claude-Code-style CLI built in Python for software engineers and job seekers who want automated, high-signal job applications without bloated web dashboards.

Instead of manually copying job descriptions, tweaking resumes, and hunting for recruiter emails, you interact with **JobKingoAI** in plain English (or slash commands) right inside **macOS Terminal**, **Linux**, or **Windows CMD / PowerShell**:

```text
jobkingoai > list out jobs for me
jobkingoai > apply 1
jobkingoai > apply all the jobs for me
```

<p align="center">
  <img src="assets/cli-preview.svg" alt="JobKingoAI Terminal Preview" width="92%" />
</p>

---

## Key Capabilities

| Feature | How It Works |
|---|---|
| **Chat-First CLI** | Type natural English (`"find fastapi jobs"`, `"apply all top jobs"`) or slash commands (`/search`, `/apply`, `/bulk`) at the `jobkingoai >` prompt. |
| **Bring Your Own Key (BYOK)** | Supports **OpenAI**, **Google Gemini**, **Anthropic Claude**, **Groq**, **Ollama (100% local/free)**, and **Custom OpenAI-compatible** APIs. |
| **Profile-Driven Job Scraper** | Concurrently fetches live remote & onsite roles from **Remotive**, **Arbeitnow**, **Jobicy**, and **Himalayas** using your profile roles and skills. |
| **Company Email & URL Scraper** | Automatically extracts recruiter/company emails (`mailto:` and page text) and direct ATS links (`Greenhouse`, `Lever`, `Ashby`, `Workable`, `Wellfound`). |
| **Profile Match Score (0–100%)** | Ranks every job by skill overlap, role alignment, and remote preference, plus optional deep AI match analysis. |
| **IIT-Style B&W PDF Resumes** | Exports clean, black-and-white serif PDFs (`Times-Roman`) with strict anti-AI-cliche and zero em-dash sanitization. |
| **100-Point Pre-Send Validator** | Blocks weak, incomplete, or AI-sounding applications before any email leaves your machine. |
| **Single & Bulk SMTP Auto-Mail** | Sends personalized emails with tailored PDF attachments via Gmail/SMTP, with **Dry-Run Safe Mode** enabled by default. |
| **Just-in-Time Rule Prompts** | Never forces long upfront forms; only asks for missing details required by the validation rubric for the target job. |

---

## Architecture

```mermaid
flowchart LR
    U["User Chat / CLI"] --> R["Chat Intent Router"]
    R --> F["Live Job & Contact Scraper"]
    F --> M["Profile Match Scorer"]
    M --> G["IIT-Style B&W PDF Resume Generator"]
    G --> V["100-Point Rule Validation Engine"]
    V -- "PASSED (>=75)" --> E["SMTP Auto-Mailer / Dry-Run Outbox"]
    V -- "BLOCKED" --> J["Just-in-Time Missing Detail Prompt"]
    E --> DB["SQLite Application Tracker"]
```

---

## Quick Start (macOS, Linux & Windows CMD)

### 1. Clone & Install

```bash
git clone https://github.com/suraj-chavda/JobKingoAI.git
cd JobKingoAI
python -m venv .venv
```

Activate your virtual environment:
- **macOS / Linux:** `source .venv/bin/activate`
- **Windows CMD:** `.venv\Scripts\activate.bat`
- **Windows PowerShell:** `.venv\Scripts\Activate.ps1`

Install JobKingoAI:

```bash
pip install -e ".[dev]"
```

### 2. Launch the Interactive CLI

```bash
jobkingoai
```

*(Or run `python -m jobkingoai`)*

---

## Command & Chat Reference

| Slash Command | Natural Chat Equivalent | Action |
|---|---|---|
| `/keys` | `"setup api key"` | Configure & test OpenAI, Gemini, Claude, Groq, or Ollama |
| `/smtp` | `"email setup"` | Configure Gmail/SMTP Auto-Mailer & Dry-Run Safe Mode |
| `/profile` | `"edit my profile"` | Quick profile setup or import an existing `.pdf`/`.txt` resume |
| `/for-me` | `"list out jobs for me"` | Auto-scrape jobs matched to your profile roles & skills |
| `/search <query>` | `"find python jobs"` | Search live job boards for a specific role or tech stack |
| `/view <#>` | `"show job 1"` | Inspect job details, skills gap, and run AI Deep Match |
| `/validate <#>` | `"check job 1"` | Preview the 100-point pre-send validation rubric |
| `/resume [#]` | `"generate my resume for 1"` | Create an IIT-style black-and-white PDF resume |
| `/apply <#>` | `"apply to job 1"` | Validate, tailor PDF + cover letter, and mail company |
| `/bulk <1,2 \| top>` | `"apply all jobs for me"` | Bulk apply to selected or all 70%+ matched jobs |
| `/tracker` | `"show my applications"` | View saved, dry-run, blocked, and emailed applications |

Direct CLI subcommands are also supported for scripting:

```bash
jobkingoai search "fastapi"
jobkingoai keys
jobkingoai smtp
jobkingoai profile
jobkingoai tracker
jobkingoai version
```

---

## Pre-Send Rule Validation Rubric

Before any email is sent, **JobKingoAI** scores the application out of **100 points**:

1. **Resume & Profile Completeness (20 pts)** — Verifies name, email, phone/GitHub/LinkedIn, skills, and blocks placeholder text.
2. **Company & Role Alignment (20 pts)** — Confirms valid recipient email (blocks `noreply@`) and explicit company/role targeting.
3. **Skills & Requirement Match (25 pts)** — Enforces minimum match threshold (`60%`) and verifies matched skills appear in the attached PDF.
4. **Human Tone & Anti-AI Check (20 pts)** — Blocks em dashes, en dashes, and AI cliché phrases, keeping emails concise (40–260 words).
5. **PDF Attachment Ready (15 pts)** — Verifies the tailored PDF resume exists and is non-empty.

---

## Frequently Asked Questions (FAQ)

**Does JobKingoAI require paid job-board APIs?**  
No. It aggregates public endpoints from Remotive, Arbeitnow, Jobicy, and Himalayas without any job-board API keys.

**Can I run JobKingoAI without an OpenAI/Gemini API key?**  
Yes. You can connect a local **Ollama** model for free, or run completely offline from LLMs using JobKingoAI's built-in heuristic matcher, template resume/cover letter engine, and IIT-style PDF generator.

**Will JobKingoAI accidentally spam companies?**  
No. **Dry-Run Safe Mode** is enabled by default (saving `.eml` previews locally), and the **100-Point Rule Validation Engine** blocks weak, unmatched, or incomplete applications before sending.

---

## Contributing & License

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Issue Templates](.github/ISSUE_TEMPLATE).

Licensed under the **MIT License** — see [LICENSE](LICENSE).
