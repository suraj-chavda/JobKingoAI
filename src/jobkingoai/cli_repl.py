"""Terminal-native text-first interactive CLI shell for JobKingoAI."""

from __future__ import annotations

import asyncio
import shlex
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from jobkingoai import __app_name__, __version__
from jobkingoai.chat import route_chat_message
from jobkingoai.config import AppConfig, PROVIDER_DEFAULTS, mask_secret
from jobkingoai.database import JobDatabase
from jobkingoai.emailer import build_mailto_url, send_application_email, test_smtp_connection
from jobkingoai.followup import draft_followup_email, send_followup_email
from jobkingoai.interview import generate_interview_prep
from jobkingoai.job_fetcher import fetch_jobs_for_profile, fetch_latest_jobs, scrape_company_contact
from jobkingoai.llm import LLMClient
from jobkingoai.matcher import apply_fast_match, compute_ai_match, compute_fast_match
from jobkingoai.models import ApplicationRecord, JobListing
from jobkingoai.resume_gen import (
    extract_text_from_file,
    generate_cover_letter,
    generate_tailored_resume_markdown,
    parse_resume_to_profile,
    save_resume_bundle,
)
from jobkingoai.validator import ValidationReport, find_placeholders, validate_application

console = Console()


@dataclass
class PreparedApplication:
    """Prepared application bundle ready for user review, editing, and sending."""

    job: JobListing
    to_email: str
    subject: str
    body: str
    resume_md: str
    pdf_path: Path
    report: ValidationReport


class JobKingoAIShell:
    """Minimal, text-first interactive CLI loop for JobKingoAI."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        db: Optional[JobDatabase] = None,
    ) -> None:
        self.config = config or AppConfig.load()
        self.db = db or JobDatabase()
        self.llm = LLMClient(self.config)
        self.jobs: List[JobListing] = self.db.list_jobs()
        if self.jobs:
            self.jobs = apply_fast_match(self.config.profile, self.jobs)

    def print_header(self) -> None:
        ai_status = (
            f"[green]{self.config.llm.provider}/{self.config.active_model()}[/]"
            if self.llm.is_ready()
            else "[yellow]not set (/keys)[/]"
        )
        prof_status = (
            f"[green]{self.config.profile.full_name}[/]"
            if self.config.profile.is_complete()
            else "[yellow]incomplete (/profile)[/]"
        )
        mail_status = (
            "[yellow]Dry-Run ON[/]"
            if self.config.smtp.dry_run
            else ("[green]Live SMTP[/]" if self.config.smtp.is_configured() else "[red]not set (/smtp)[/]")
        )
        console.print(
            Panel.fit(
                f"[bold cyan]{__app_name__}[/] v{__version__}   |   "
                f"AI: {ai_status}   |   Profile: {prof_status}   |   Mailer: {mail_status}\n"
                f"[dim]Chat naturally (e.g. 'find jobs for me', 'apply 1', 'apply all') or use /help[/]",
                border_style="cyan",
            )
        )

    def print_help(self) -> None:
        tbl = Table(show_header=True, header_style="bold cyan", box=None)
        tbl.add_column("Command", style="bold white", width=22)
        tbl.add_column("What it does", style="dim")
        rows = [
            ("/keys", "Configure & test your LLM API key (OpenAI, Gemini, Claude, Groq, Ollama)"),
            ("/smtp", "Configure & test company Auto-Mail (Gmail/SMTP) and Dry-Run mode"),
            ("/profile", "Fill your details or import an existing PDF/TXT resume"),
            ("/search [query]", "Fetch latest live jobs and rank by your Profile Match Score"),
            ("/for-me", "Auto-scrape jobs tailored to your profile roles and skills"),
            ("/jobs", "Show the currently loaded & ranked jobs table"),
            ("/view <#>", "Read job # details, matched/missing skills, and run AI Deep Match"),
            ("/validate <#>", "Run pre-send Rule Validation Rubric on job # before applying"),
            ("/resume [#]", "Generate tailored ATS-standard PDF resume (for job # or general)"),
            ("/apply <#>", "Auto-apply to a single job (tailor PDF + review/edit + email)"),
            ("/mail <email>", "Tailor resume & email for an existing recruiter/company email"),
            ("/bulk <1,2,3 | top>", "Prepare, review/modify, and bulk apply to jobs"),
            ("/tracker", "View your applied / emailed / saved jobs and update status"),
            ("/pipeline", "Visualize your application pipeline stages"),
            ("/analytics", "View conversion rates, match averages, and top skills"),
            ("/interview <#>", "Generate tailored technical, STAR, & system-design prep"),
            ("/followup", "Draft, review, and send follow-up emails for past applications"),
            ("/web", "Launch responsive Web Dashboard (desktop, mobile, browser)"),
            ("/history", "Show recent saved chat conversation"),
            ("/clear", "Clear saved chat conversation history"),
            ("/reset [scope]", "Clear saved data (jobs | apps | resumes | chat | all)"),
            ("/help", "Show this command list"),
            ("/exit", "Quit JobKingoAI"),
        ]
        for cmd, desc in rows:
            tbl.add_row(cmd, desc)
        console.print(tbl)

    def run(self) -> None:
        self.print_header()
        if not self.llm.is_ready():
            console.print(
                "[bold yellow]AI setup is mandatory before using JobKingoAI.[/]\n"
                "[dim]Configure OpenAI, Gemini, Anthropic, Groq, OpenRouter, or free local Ollama.[/]"
            )
            self.cmd_keys()
        if not self.config.profile.is_complete():
            console.print("[dim]Tip: Run /profile to enter your skills and experience.[/]")

        while True:
            try:
                raw = console.input("\n[bold cyan]jobkingoai >[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\nBye.")
                break

            if not raw:
                continue

            if not self.handle_line(raw):
                break

    def handle_line(self, raw: str) -> bool:
        """Process one interactive command line. Returns False to exit."""
        cleaned = raw.lstrip("/").strip()
        try:
            parts = shlex.split(cleaned)
        except ValueError:
            parts = cleaned.split()

        if not parts:
            return True

        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("exit", "quit", "q"):
            console.print("Bye.")
            return False

        is_slash = raw.lstrip().startswith("/")
        if not is_slash:
            self.db.add_chat_message("user", raw)

        if cmd in ("help", "?"):
            self.print_help()
        elif cmd == "keys":
            self.cmd_keys()
        elif not self.llm.is_ready():
            console.print(
                "[bold red]AI is mandatory.[/] Please configure your AI provider first with [bold]/keys[/] "
                "(supports OpenAI, Gemini, Anthropic, Groq, OpenRouter, or local Ollama)."
            )
            return True
        elif cmd == "smtp":
            self.cmd_smtp()
        elif cmd == "profile":
            self.cmd_profile()
        elif cmd == "history":
            self.cmd_history()
        elif cmd == "clear":
            self.cmd_clear()
        elif cmd == "reset":
            self.cmd_reset(args[0] if args else "")
        elif cmd in ("mail", "custom-apply"):
            self.cmd_custom_apply(args[0] if args else "", " ".join(args[1:]))
        elif cmd in ("search", "s", "fetch"):
            if args:
                self.cmd_search(" ".join(args))
            elif self.config.profile.skills or self.config.profile.target_roles:
                self.cmd_for_me()
            else:
                query = Prompt.ask("Search role/skill", default=self.config.default_search_query)
                self.cmd_search(query)
        elif cmd in ("for-me", "forme", "auto", "find"):
            self.cmd_for_me()
        elif cmd == "jobs":
            self.print_jobs_table()
        elif cmd in ("view", "v", "match"):
            self.cmd_view(args[0] if args else "")
        elif cmd in ("validate", "check"):
            self.cmd_validate(args[0] if args else "")
        elif cmd in ("resume", "r"):
            self.cmd_resume(args[0] if args else "")
        elif cmd in ("apply", "a"):
            self.cmd_apply(args[0] if args else "")
        elif cmd in ("bulk", "b"):
            self.cmd_bulk(" ".join(args))
        elif cmd in ("tracker", "t"):
            self.cmd_tracker()
        elif cmd == "pipeline":
            self.cmd_pipeline()
        elif cmd == "analytics":
            self.cmd_analytics()
        elif cmd == "interview":
            self.cmd_interview(args[0] if args else "")
        elif cmd == "followup":
            self.cmd_followup()
        elif cmd == "web":
            self.cmd_web()
        elif cmd.isdigit():
            self.cmd_view(cmd)
        else:
            # Chat-first natural language routing with conversation memory
            history = self.db.get_chat_history(limit=12)
            with console.status("Thinking...") if self.llm.is_ready() else console.status("Routing..."):
                act = asyncio.run(
                    route_chat_message(
                        raw,
                        self.llm,
                        profile=self.config.profile,
                        jobs=self.jobs,
                        history=history,
                    )
                )
            if act.profile_updates:
                self._apply_profile_updates(act.profile_updates)

            if act.reply:
                console.print(f"\n[bold cyan]AI:[/] {act.reply}")
                self.db.add_chat_message("assistant", act.reply, action=act.action)

            if act.suggestions:
                console.print("[dim]Next suggestions: " + " | ".join(act.suggestions) + "[/]")

            dispatch = {
                "for_me": lambda: self.cmd_for_me(),
                "search": lambda: self.cmd_search(act.arg or self.config.default_search_query),
                "jobs": lambda: self.print_jobs_table(),
                "view": lambda: self.cmd_view(act.arg),
                "validate": lambda: self.cmd_validate(act.arg),
                "resume": lambda: self.cmd_resume(act.arg),
                "apply": lambda: self.cmd_apply(act.arg),
                "bulk": lambda: self.cmd_bulk(act.arg),
                "custom_apply": lambda: self.cmd_custom_apply(
                    act.custom_email or act.arg, act.custom_context or raw
                ),
                "tracker": lambda: self.cmd_tracker(),
                "pipeline": lambda: self.cmd_pipeline(),
                "analytics": lambda: self.cmd_analytics(),
                "interview": lambda: self.cmd_interview(act.arg),
                "followup": lambda: self.cmd_followup(),
                "web": lambda: self.cmd_web(),
                "profile": lambda: self.cmd_profile(),
                "keys": lambda: self.cmd_keys(),
                "smtp": lambda: self.cmd_smtp(),
                "history": lambda: self.cmd_history(),
                "clear": lambda: self.cmd_clear(),
                "help": lambda: self.print_help(),
            }
            if act.action in dispatch:
                dispatch[act.action]()
            elif not act.reply:
                fallback = "Type /help to see commands."
                console.print(fallback)
                self.db.add_chat_message("assistant", fallback, action="reply")
        return True

    # --- Commands ---

    def cmd_keys(self) -> None:
        console.print("\n[bold cyan]LLM Provider & API Key Setup[/]")
        provider = Prompt.ask(
            "Provider",
            choices=["openai", "gemini", "anthropic", "groq", "openrouter", "ollama", "custom"],
            default=self.config.llm.provider,
        )
        self.config.llm.provider = provider
        if provider != "ollama":
            cur = mask_secret(self.config.active_api_key(provider))
            key = Prompt.ask(f"API Key (leave blank to keep {cur})", password=True, default="")
            if key.strip():
                self.config.llm.api_keys[provider] = key.strip()
        if provider == "custom":
            self.config.llm.custom_base_url = Prompt.ask(
                "Custom Base URL",
                default=self.config.llm.custom_base_url or "https://api.openai.com/v1",
            )
        model = Prompt.ask("Model", default=self.config.active_model(provider) or PROVIDER_DEFAULTS.get(provider, ""))
        self.config.llm.models[provider] = model.strip()
        self.config.save()
        self.llm = LLMClient(self.config)

        if Confirm.ask("Test LLM connection now?", default=True):
            with console.status("Testing LLM connection..."):
                ok, msg = asyncio.run(self.llm.test_connection())
            console.print(f"[green]{msg}[/]" if ok else f"[red]{msg}[/]")

    def cmd_smtp(self) -> None:
        console.print("\n[bold cyan]Company Auto-Mail (SMTP) Setup[/]")
        self.config.smtp.host = Prompt.ask("SMTP Host", default=self.config.smtp.host)
        self.config.smtp.port = IntPrompt.ask("SMTP Port", default=self.config.smtp.port)
        self.config.smtp.username = Prompt.ask("SMTP Email / Username", default=self.config.smtp.username)
        cur_pw = mask_secret(self.config.smtp.password)
        pw = Prompt.ask(f"App Password (leave blank to keep {cur_pw})", password=True, default="")
        if pw.strip():
            self.config.smtp.password = pw.strip()
        self.config.smtp.dry_run = Confirm.ask(
            "Keep Dry-Run Safe Mode ON? (saves .eml preview instead of sending real mail)",
            default=self.config.smtp.dry_run,
        )
        self.config.save()

        if self.config.smtp.is_configured() and Confirm.ask("Test SMTP login now?", default=True):
            with console.status("Testing SMTP..."):
                ok, msg = test_smtp_connection(self.config.smtp)
            console.print(f"[green]{msg}[/]" if ok else f"[red]{msg}[/]")
        else:
            console.print("[green]SMTP settings saved.[/]")

    def _smart_summary(self, p) -> str:
        """Auto-generate a concise, human-sounding summary from role, years, and skills."""
        skills_str = ", ".join(p.skills[:6]) or "modern web and backend technologies"
        role = p.headline or (p.target_roles[0] if p.target_roles else "Software Engineer")
        yrs = f"{p.experience_years}+ years of experience" if p.experience_years else "hands-on experience"
        return (
            f"{role} with {yrs} building production applications using {skills_str}. "
            f"Focused on reliable architecture, clean APIs, and shipping features end to end."
        )

    @staticmethod
    def _normalize_social_url(val: str, prefix: str) -> str:
        v = val.strip()
        if not v:
            return ""
        if v.startswith(("http://", "https://")):
            return v
        if "." in v:
            return f"https://{v}"
        return f"{prefix}{v.lstrip('/')}"

    def cmd_profile(self) -> None:
        console.print("\n[bold cyan]Quick Profile Setup[/] [dim](press Enter to keep defaults or skip)[/]")
        if Confirm.ask("Import from an existing resume (.pdf / .txt / .md)?", default=False):
            path_str = Prompt.ask("Resume file path")
            try:
                text = extract_text_from_file(Path(path_str))
                with console.status("Parsing resume..."):
                    parsed = asyncio.run(parse_resume_to_profile(text, self.llm))
                self.config.profile = parsed
                self.config.save()
                console.print(f"[green]Imported profile for {parsed.full_name} ({len(parsed.skills)} skills).[/]")
                return
            except Exception as exc:
                console.print(f"[red]Import failed: {exc}[/]")

        p = self.config.profile
        p.full_name = Prompt.ask("Name", default=p.full_name)
        p.email = Prompt.ask("Email", default=p.email)
        p.headline = Prompt.ask("Current/Target Role", default=p.headline or "Fullstack AI Engineer")
        p.experience_years = IntPrompt.ask("Years of Experience", default=p.experience_years)
        skills_raw = Prompt.ask("Top Skills (comma-separated)", default=", ".join(p.skills))
        p.skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

        if not p.target_roles:
            p.target_roles = [p.headline]
        roles_raw = Prompt.ask("Target Roles (comma-separated)", default=", ".join(p.target_roles))
        p.target_roles = [r.strip() for r in roles_raw.split(",") if r.strip()] or [p.headline]

        links_raw = Prompt.ask(
            "Phone, GitHub, or LinkedIn (optional, comma-separated)",
            default=", ".join(x for x in [p.phone, p.github_url, p.linkedin_url] if x),
        )
        for item in [x.strip() for x in links_raw.split(",") if x.strip()]:
            if "github" in item.lower():
                p.github_url = self._normalize_social_url(item, "https://github.com/")
            elif "linkedin" in item.lower() or "-" in item and not item.startswith("+") and not item[0].isdigit():
                p.linkedin_url = self._normalize_social_url(item, "https://linkedin.com/in/")
            elif any(ch.isdigit() for ch in item):
                p.phone = item

        if not p.summary.strip():
            p.summary = self._smart_summary(p)
            if self.llm.is_ready():
                try:
                    with console.status("Crafting smart profile summary..."):
                        prompt = (
                            f"Write a 2-sentence plain-English resume summary for {p.full_name}, "
                            f"a {p.headline} with {p.experience_years} years of experience in {', '.join(p.skills)}. "
                            f"Target roles: {', '.join(p.target_roles)}. No em dashes, no buzzwords."
                        )
                        p.summary = asyncio.run(self.llm.complete(prompt)).strip()
                except Exception:
                    pass

        self.config.save()
        if self.jobs:
            self.jobs = apply_fast_match(self.config.profile, self.jobs)
            self.db.upsert_jobs(self.jobs)
        console.print(f"[green]Profile saved![/] Auto-generated summary:\n[dim]{p.summary}[/]")

    def cmd_search(self, query: str) -> None:
        self.config.default_search_query = query
        self.config.save()
        remote_only = self.config.profile.preferred_remote
        with console.status(f"Fetching live jobs for '{query}'..."):
            jobs, warnings = asyncio.run(fetch_latest_jobs(query=query, remote_only=remote_only))
        for w in warnings:
            console.print(f"[yellow]Warning:[/] {w}")
        if not jobs:
            console.print("[yellow]No jobs found for that query.[/]")
            return
        scored = apply_fast_match(self.config.profile, jobs)
        self.db.upsert_jobs(scored)
        self.jobs = apply_fast_match(self.config.profile, self.db.list_jobs())
        self.print_jobs_table()

    def cmd_for_me(self) -> None:
        with console.status("Scraping jobs matching your profile roles & skills..."):
            jobs, warnings = asyncio.run(fetch_jobs_for_profile(self.config.profile))
        for w in warnings[:3]:
            console.print(f"[yellow]Warning:[/] {w}")
        if not jobs:
            console.print("[yellow]No jobs found for your profile yet. Try /search <keyword>.[/]")
            return
        scored = apply_fast_match(self.config.profile, jobs)
        self.db.upsert_jobs(scored)
        self.jobs = apply_fast_match(self.config.profile, self.db.list_jobs())
        self.print_jobs_table()

    def print_jobs_table(self, limit: int = 25) -> None:
        if not self.jobs:
            console.print("[dim]No cached jobs yet. Run /search <role> first.[/]")
            return
        tbl = Table(show_header=True, header_style="bold cyan")
        tbl.add_column("#", justify="right", style="dim", width=4)
        tbl.add_column("Match", justify="right", width=7)
        tbl.add_column("Role", style="bold white", max_width=36)
        tbl.add_column("Company", max_width=22)
        tbl.add_column("Company Email", style="yellow", max_width=26)
        tbl.add_column("Source", style="dim", width=10)

        for idx, j in enumerate(self.jobs[:limit], start=1):
            color = "green" if j.match_score >= 75 else ("cyan" if j.match_score >= 55 else "yellow")
            tbl.add_row(
                str(idx),
                f"[{color}]{j.match_score}%[/]",
                j.title[:36],
                j.company[:22],
                j.apply_email or "Web URL",
                j.source,
            )
        console.print(tbl)
        console.print("[dim]Next: /view <#>  |  /resume <#>  |  /apply <#>  |  /bulk 1,2,3  |  /bulk top[/]")

    def _get_job_by_num(self, num_str: str) -> Optional[JobListing]:
        if not self.jobs:
            console.print("[yellow]No jobs loaded. Run /search <role> first.[/]")
            return None
        if not num_str.isdigit():
            num_str = Prompt.ask("Enter job # from table", default="1")
        if not num_str.isdigit():
            console.print("[red]Invalid job number.[/]")
            return None
        idx = int(num_str) - 1
        if idx < 0 or idx >= len(self.jobs):
            console.print(f"[red]Job # must be between 1 and {len(self.jobs)}.[/]")
            return None
        return self.jobs[idx]

    def cmd_view(self, num_str: str) -> None:
        job = self._get_job_by_num(num_str)
        if not job:
            return
        console.print(f"\n[bold cyan]{job.title}[/] at [bold]{job.company}[/]")
        console.print(
            f"Match: [bold green]{job.match_score}%[/]  |  Location: {job.location}  |  "
            f"Email: [yellow]{job.apply_email or 'Not listed'}[/]  |  URL: {job.url}"
        )
        console.print(f"Matched Skills: [green]{', '.join(job.matched_skills) or 'None'}[/]")
        console.print(f"Missing Skills: [magenta]{', '.join(job.missing_skills) or 'None'}[/]")
        fast = compute_fast_match(self.config.profile, job)
        console.print(f"Experience Fit: [cyan]{fast.experience_fit}[/]  |  Salary: [cyan]{fast.salary_fit}[/]")
        if fast.skill_evidence:
            console.print("[bold]Resume Skill Evidence:[/]")
            for sk, lines in list(fast.skill_evidence.items())[:5]:
                console.print(f"  [green]{sk}[/]: {lines[0]}")
        console.print("")
        console.print(job.description[:1800] + ("..." if len(job.description) > 1800 else ""))

        if self.llm.is_ready() and Confirm.ask("\nRun AI Deep Match analysis?", default=False):
            with console.status("Analyzing match with AI..."):
                res = asyncio.run(compute_ai_match(self.config.profile, job, self.llm))
            job.match_score = res.score
            job.matched_skills = res.matched_skills
            job.missing_skills = res.missing_skills
            job.ai_notes = f"{res.summary} {res.tailored_pitch}".strip()
            self.db.upsert_jobs([job])
            console.print(f"[bold green]AI Score: {res.score}%[/] - {res.summary}")
            if res.tailored_pitch:
                console.print(f"[cyan]Pitch:[/] {res.tailored_pitch}")

        if job.url and Confirm.ask("Open job URL in browser?", default=False):
            webbrowser.open(job.url)

    def cmd_resume(self, num_str: str) -> None:
        job: Optional[JobListing] = None
        if num_str.strip():
            job = self._get_job_by_num(num_str)
            if not job:
                return
        target = f"{job.title} at {job.company}" if job else "General Profile"
        with console.status(f"Generating ATS-standard resume PDF for {target}..."):
            md = asyncio.run(generate_tailored_resume_markdown(self.config.profile, job, self.llm))
            pdf_path = save_resume_bundle(
                md,
                candidate_name=self.config.profile.full_name or "candidate",
                company=job.company if job else "general",
                role=job.title if job else "resume",
            )
        console.print(f"[bold green]Resume saved:[/] {pdf_path}")

    def _print_validation_report(self, report: ValidationReport) -> None:
        tbl = Table(title="Pre-Send Rule Validation Rubric", show_header=True, header_style="bold cyan")
        tbl.add_column("Rule", width=28)
        tbl.add_column("Status", width=8)
        tbl.add_column("Score", justify="right", width=8)
        tbl.add_column("Detail")
        for c in report.checks:
            color = "green" if c.status == "PASS" else ("yellow" if c.status == "WARN" else "red")
            tbl.add_row(c.name, f"[{color}]{c.status}[/]", f"{c.points}/{c.max_points}", c.detail)
        console.print(tbl)
        verdict = "[bold green]PASSED[/]" if report.passed else "[bold red]BLOCKED[/]"
        console.print(f"Validation Score: [bold]{report.total_score}/100[/]  |  Verdict: {verdict}\n")

    def cmd_validate(self, num_str: str) -> None:
        job = self._get_job_by_num(num_str)
        if not job:
            return
        with console.status(f"Running Rule Validation Engine for {job.title} @ {job.company}..."):
            md = asyncio.run(generate_tailored_resume_markdown(self.config.profile, job, self.llm))
            cover = asyncio.run(generate_cover_letter(self.config.profile, job, self.llm))
            subject = f"Application for {job.title} - {self.config.profile.full_name or 'Candidate'}"
            report = validate_application(
                profile=self.config.profile,
                job=job,
                resume_md=md,
                cover_letter=cover,
                subject=subject,
                to_email=job.apply_email,
                pdf_path=None,
            )
        self._print_validation_report(report)

    def _ask_missing_for_job(self, job: JobListing) -> None:
        """Ask only the specific details missing for this job's validation rules."""
        p = self.config.profile
        changed = False
        if not p.full_name.strip():
            p.full_name = Prompt.ask("Your Name (needed for resume & email)").strip()
            changed = True
        if not p.email.strip():
            p.email = Prompt.ask("Your Email (needed for Reply-To & resume)").strip()
            changed = True
        if len(p.skills) < 3:
            extra = Prompt.ask("Your Top Skills (comma-separated)", default=", ".join(p.skills))
            p.skills = [s.strip() for s in extra.split(",") if s.strip()]
            changed = True
        if job.missing_skills:
            gap_hint = ", ".join(job.missing_skills[:4])
            ans = Prompt.ask(
                f"{job.company} mentions [{gap_hint}]. Any you know? (comma-sep or Enter to skip)",
                default="",
            ).strip()
            if ans:
                for s in ans.split(","):
                    if s.strip() and s.strip() not in p.skills:
                        p.skills.append(s.strip())
                changed = True
        if changed:
            if not p.summary.strip():
                p.summary = self._smart_summary(p)
            self.config.save()
            apply_fast_match(p, [job])

    def _apply_profile_updates(self, updates: Dict[str, Any]) -> None:
        """Merge extracted profile fields from natural chat into config and save."""
        p = self.config.profile
        changed_fields: List[str] = []

        for key in ("full_name", "email", "phone", "location", "headline", "summary"):
            val = updates.get(key)
            if isinstance(val, str) and val.strip():
                setattr(p, key, val.strip())
                changed_fields.append(key)

        if "experience_years" in updates:
            try:
                yrs = int(updates["experience_years"])
                if yrs >= 0:
                    p.experience_years = yrs
                    changed_fields.append("experience_years")
            except (TypeError, ValueError):
                pass

        if isinstance(updates.get("github_url"), str) and updates["github_url"].strip():
            p.github_url = self._normalize_social_url(updates["github_url"], "https://github.com/")
            changed_fields.append("github_url")
        if isinstance(updates.get("linkedin_url"), str) and updates["linkedin_url"].strip():
            p.linkedin_url = self._normalize_social_url(updates["linkedin_url"], "https://linkedin.com/in/")
            changed_fields.append("linkedin_url")

        if isinstance(updates.get("skills"), list):
            cleaned = [str(s).strip() for s in updates["skills"] if str(s).strip()]
            if cleaned:
                p.skills = cleaned
                changed_fields.append("skills")
        if isinstance(updates.get("skills_add"), list):
            added = False
            for s in updates["skills_add"]:
                s_clean = str(s).strip()
                if s_clean and s_clean.lower() not in {x.lower() for x in p.skills}:
                    p.skills.append(s_clean)
                    added = True
            if added:
                changed_fields.append("skills")

        if isinstance(updates.get("target_roles"), list):
            roles = [str(r).strip() for r in updates["target_roles"] if str(r).strip()]
            if roles:
                p.target_roles = roles
                changed_fields.append("target_roles")

        if changed_fields:
            if not p.summary.strip() and p.skills:
                p.summary = self._smart_summary(p)
            self.config.save()
            if self.jobs:
                self.jobs = apply_fast_match(p, self.jobs)
                self.db.upsert_jobs(self.jobs)
            console.print(f"[green]Updated profile:[/] {', '.join(dict.fromkeys(changed_fields))}")

    def cmd_history(self) -> None:
        history = self.db.get_chat_history(limit=20)
        if not history:
            console.print("[dim]No saved conversation history yet.[/]")
            return
        for msg in history:
            who = "[bold cyan]You[/]" if msg["role"] == "user" else "[bold green]AI[/]"
            console.print(f"{who} [dim]({msg['created_at'][:16]})[/]: {msg['content']}")

    def cmd_clear(self) -> None:
        self.db.clear_chat_history()
        console.print("[green]Conversation history cleared.[/]")

    def cmd_reset(self, scope: str = "") -> None:
        from jobkingoai.config import get_outbox_dir, get_resumes_dir

        target = scope.strip().lower() or Prompt.ask(
            "What do you want to clear?",
            choices=["jobs", "apps", "resumes", "outbox", "chat", "all", "cancel"],
            default="cancel",
        )
        if target == "cancel":
            return
        if target in ("jobs", "all"):
            n = self.db.clear_jobs()
            self.jobs = []
            console.print(f"[green]Cleared {n} cached jobs.[/]")
        if target in ("apps", "all"):
            n = self.db.clear_applications()
            console.print(f"[green]Cleared {n} applications & interview sessions.[/]")
        if target in ("chat", "all"):
            self.db.clear_chat_history()
            console.print("[green]Cleared chat history.[/]")
        if target in ("resumes", "all"):
            cnt = 0
            for f in get_resumes_dir().glob("*"):
                if f.is_file() and f.suffix.lower() in (".pdf", ".md"):
                    f.unlink()
                    cnt += 1
            console.print(f"[green]Removed {cnt} generated resume files.[/]")
        if target in ("outbox", "all"):
            cnt = 0
            for f in get_outbox_dir().glob("*.eml"):
                f.unlink()
                cnt += 1
            console.print(f"[green]Removed {cnt} outbox .eml previews.[/]")

    def _prepare_application(self, job: JobListing, to_email: str) -> PreparedApplication:
        """Generate tailored PDF, cover letter, subject, and validation report."""
        md = asyncio.run(generate_tailored_resume_markdown(self.config.profile, job, self.llm))
        pdf_path = save_resume_bundle(
            md,
            candidate_name=self.config.profile.full_name or "candidate",
            company=job.company,
            role=job.title,
        )
        cover = asyncio.run(generate_cover_letter(self.config.profile, job, self.llm))
        candidate_label = self.config.profile.full_name.strip()
        subject = f"Application for {job.title} - {candidate_label}" if candidate_label else f"Application for {job.title}"
        report = validate_application(
            profile=self.config.profile,
            job=job,
            resume_md=md,
            cover_letter=cover,
            subject=subject,
            to_email=to_email.strip() or "web@apply.local",
            pdf_path=pdf_path,
        )
        return PreparedApplication(
            job=job,
            to_email=to_email.strip(),
            subject=subject,
            body=cover,
            resume_md=md,
            pdf_path=pdf_path,
            report=report,
        )

    def _revalidate_prepared(self, prep: PreparedApplication) -> None:
        prep.report = validate_application(
            profile=self.config.profile,
            job=prep.job,
            resume_md=prep.resume_md,
            cover_letter=prep.body,
            subject=prep.subject,
            to_email=prep.to_email or "web@apply.local",
            pdf_path=prep.pdf_path,
        )

    @staticmethod
    def _prompt_multiline_body(current_body: str) -> str:
        console.print("[dim]Enter new email body (finish with a line containing only '.done', or just '.done' to keep current):[/]")
        lines: List[str] = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip() == ".done":
                break
            lines.append(line)
        new_text = "\n".join(lines).strip()
        return new_text or current_body

    def _edit_prepared(self, prep: PreparedApplication) -> None:
        """Let user edit recipient, subject, body, or rewrite with AI."""
        what = Prompt.ask(
            "Modify what?",
            choices=["recipient", "subject", "body", "ai-rewrite", "back"],
            default="body",
        )
        if what == "back":
            return
        if what == "recipient":
            prep.to_email = Prompt.ask("Company Email", default=prep.to_email).strip()
        elif what == "subject":
            prep.subject = Prompt.ask("Subject", default=prep.subject).strip()
        elif what == "body":
            prep.body = self._prompt_multiline_body(prep.body)
        elif what == "ai-rewrite":
            if not self.llm.is_ready():
                console.print("[yellow]LLM is not configured (/keys). Use 'body' to edit manually.[/]")
            else:
                instr = Prompt.ask("How should AI adjust the email?", default="Make it shorter and highlight backend impact")
                try:
                    with console.status("Rewriting email with AI..."):
                        prompt = (
                            f"Rewrite this job application email for {prep.job.title} at {prep.job.company}.\n"
                            f"Candidate: {self.config.profile.full_name} ({self.config.profile.email})\n"
                            f"Instruction: {instr}\n"
                            f"Rules: Never use placeholders like [Company] or [Your Name]. No em dashes.\n\n"
                            f"CURRENT EMAIL:\n{prep.body}"
                        )
                        prep.body = asyncio.run(self.llm.complete(prompt)).strip()
                except Exception as exc:
                    console.print(f"[red]AI rewrite failed: {exc}[/]")
        self._revalidate_prepared(prep)

    def _send_prepared(self, prep: PreparedApplication) -> tuple[bool, str, str]:
        """Send a prepared application (or save if no email) and record in tracker."""
        placeholders = find_placeholders(f"{prep.subject}\n{prep.body}")
        if placeholders:
            msg = f"Blocked: unresolved placeholder(s): {', '.join(placeholders[:5])}"
            return False, "Blocked", msg

        if prep.to_email:
            ok, msg = send_application_email(
                smtp_cfg=self.config.smtp,
                to_email=prep.to_email,
                subject=prep.subject,
                body=prep.body,
                attachment_path=prep.pdf_path,
                candidate_name=self.config.profile.full_name,
                candidate_email=self.config.profile.email,
            )
            status = ("Dry-Run" if self.config.smtp.dry_run else "Emailed") if ok else "Failed"
        else:
            ok, msg = True, "Saved to tracker (no company email; apply via URL)."
            status = "Saved"

        self.db.record_application(
            ApplicationRecord(
                job_id=prep.job.id,
                job_title=prep.job.title,
                company=prep.job.company,
                apply_email=prep.to_email,
                apply_url=prep.job.url,
                match_score=prep.job.match_score,
                status=status,
                resume_path=str(prep.pdf_path),
                cover_letter=prep.body,
                notes=msg,
            )
        )
        return ok, status, msg

    def _review_and_send_single(self, prep: PreparedApplication) -> None:
        """Interactive preview, validation, and modification loop before sending."""
        while True:
            self._print_validation_report(prep.report)
            console.print(f"[bold]To:[/] {prep.to_email or '[dim](none - save only)[/]'}")
            console.print(f"[bold]Subject:[/] {prep.subject}")
            console.print(f"[bold]Attachment:[/] {prep.pdf_path}")
            console.print(Panel(prep.body, title="Email Body Preview", border_style="cyan"))

            placeholders = find_placeholders(f"{prep.subject}\n{prep.body}")
            if placeholders:
                console.print(f"[bold red]Blocked:[/] Unresolved placeholders detected: {', '.join(placeholders[:5])}")
                console.print("[yellow]Please edit the email before sending.[/]")

            is_save_only = not bool(prep.to_email.strip())
            primary_action = "save" if is_save_only else "send"
            choices = [primary_action, "edit", "cancel"] if is_save_only else [primary_action, "mailto", "edit", "cancel"]
            choice = Prompt.ask(
                "Action",
                choices=choices,
                default="save" if is_save_only else ("edit" if (placeholders or not prep.report.passed) else "send"),
            )
            if choice == "cancel":
                console.print("[dim]Cancelled.[/]")
                return
            if choice == "edit":
                self._edit_prepared(prep)
                continue
            if choice == "mailto":
                ok_uri, uri_or_err = build_mailto_url(prep.to_email, prep.subject, prep.body)
                if not ok_uri:
                    console.print(f"[red]{uri_or_err}[/]")
                    continue
                webbrowser.open(uri_or_err)
                self.db.record_application(
                    ApplicationRecord(
                        job_id=prep.job.id,
                        job_title=prep.job.title,
                        company=prep.job.company,
                        apply_email=prep.to_email,
                        apply_url=prep.job.url,
                        match_score=prep.job.match_score,
                        status="Mailto",
                        resume_path=str(prep.pdf_path),
                        cover_letter=prep.body,
                        notes=f"Opened mailto draft; attach {prep.pdf_path.name}",
                    )
                )
                console.print(f"[green]Opened in your mail app![/] Remember to attach: [bold]{prep.pdf_path}[/]")
                return
            if not is_save_only:
                if placeholders:
                    console.print("[red]Cannot send an email containing placeholders. Please edit it first.[/]")
                    continue
                has_critical = any(c.critical for c in prep.report.checks)
                if has_critical:
                    console.print("[red]Blocked by strict validation rules (critical check failed). Please edit or fix missing details.[/]")
                    continue
                if not prep.report.passed:
                    if not Confirm.ask("[yellow]Validation score below threshold.[/] Send anyway?", default=False):
                        continue
            ok, _status, msg = self._send_prepared(prep)
            console.print(f"[green]{msg}[/]" if ok else f"[red]{msg}[/]")
            return

    def cmd_apply(self, num_str: str) -> None:
        job = self._get_job_by_num(num_str)
        if not job:
            return
        existing = self.db.has_applied(
            job_id=job.id,
            apply_email=job.apply_email,
            company=job.company,
            title=job.title,
        )
        if existing:
            console.print(
                f"[yellow]Duplicate prevented:[/] You already have an application for "
                f"[bold]{existing.job_title} @ {existing.company}[/] (status: {existing.status}, {existing.updated_at[:10]})."
            )
            if not Confirm.ask("Prepare a new application anyway?", default=False):
                return
        console.print(f"\n[bold cyan]Auto-Apply:[/] {job.title} at {job.company}")
        mode = "DRY-RUN (saves .eml preview)" if self.config.smtp.dry_run else "LIVE SMTP"
        console.print(f"Mailer mode: [yellow]{mode}[/]")

        self._ask_missing_for_job(job)
        if not job.apply_email and job.url:
            try:
                with console.status("Scraping job page for company email / direct apply URL..."):
                    email, url = asyncio.run(scrape_company_contact(job))
                    if email:
                        self.db.upsert_jobs([job])
                        console.print(f"[green]Found company email:[/] {email}")
                    elif url:
                        console.print(f"[dim]Direct apply URL:[/] {url}")
            except Exception as exc:
                console.print(f"[yellow]Could not scrape contact info: {exc}[/]")

        to_email = Prompt.ask("Company Email (leave blank to save for web apply)", default=job.apply_email)
        try:
            with console.status("Generating tailored PDF resume & cover letter..."):
                prep = self._prepare_application(job, to_email)
        except Exception as exc:
            console.print(f"[red]Failed to prepare application: {exc}[/]")
            return

        self._review_and_send_single(prep)

    def cmd_custom_apply(self, to_email: str = "", context: str = "") -> None:
        """Tailor a resume and prepare/send an email for an existing recipient email or JD."""
        console.print("\n[bold cyan]Custom Email & Tailored Resume[/]")
        target_email = to_email.strip() or Prompt.ask("Recipient Email").strip()
        if not target_email or "@" not in target_email:
            console.print("[red]A valid recipient email address is required.[/]")
            return

        company = Prompt.ask("Company Name", default=target_email.split("@")[-1].split(".")[0].capitalize()).strip()
        default_role = self.config.profile.headline or (
            self.config.profile.target_roles[0] if self.config.profile.target_roles else "Software Engineer"
        )
        role = Prompt.ask("Target Role", default=default_role).strip()
        jd_context = context.strip()
        if not jd_context or jd_context == target_email:
            jd_context = Prompt.ask("Paste job description / existing email context (optional)", default="").strip()

        job = JobListing(
            id=f"custom_{target_email}_{company}".lower().replace(" ", "_"),
            title=role,
            company=company,
            apply_email=target_email,
            description=jd_context or f"{role} opportunity at {company}.",
            source="custom",
        )
        apply_fast_match(self.config.profile, [job])
        self._ask_missing_for_job(job)

        try:
            with console.status(f"Tailoring ATS-standard PDF resume & email for {company}..."):
                prep = self._prepare_application(job, target_email)
        except Exception as exc:
            console.print(f"[red]Failed to prepare application: {exc}[/]")
            return

        self._review_and_send_single(prep)

    def _print_bulk_queue(self, queue: List[PreparedApplication]) -> None:
        tbl = Table(title="Prepared Bulk Applications (Pre-Send Review)", show_header=True, header_style="bold cyan")
        tbl.add_column("#", justify="right", width=4)
        tbl.add_column("Role", max_width=28)
        tbl.add_column("Company", max_width=18)
        tbl.add_column("To Email", style="yellow", max_width=24)
        tbl.add_column("Validation", width=16)
        tbl.add_column("Subject", max_width=32)

        for idx, prep in enumerate(queue, start=1):
            placeholders = find_placeholders(f"{prep.subject}\n{prep.body}")
            if placeholders:
                status_str = "[red]BLOCKED (placeholder)[/]"
            elif not prep.to_email:
                status_str = "[dim]No email (Save)[/]"
            elif prep.report.passed:
                status_str = f"[green]READY ({prep.report.total_score}/100)[/]"
            else:
                status_str = f"[yellow]WARN ({prep.report.total_score}/100)[/]"
            tbl.add_row(
                str(idx),
                prep.job.title[:28],
                prep.job.company[:18],
                prep.to_email or "(Web apply only)",
                status_str,
                prep.subject[:32],
            )
        console.print(tbl)

    def cmd_bulk(self, arg_str: str) -> None:
        if not self.jobs:
            console.print("[yellow]No jobs loaded. Run /search <role> first.[/]")
            return
        spec = arg_str.strip() or Prompt.ask("Enter job numbers (e.g. 1,2,3), 'all', or 'top' for 70%+", default="top")
        selected: List[JobListing] = []
        if spec.lower() == "all":
            selected = list(self.jobs)
        elif spec.lower() == "top":
            selected = [j for j in self.jobs if j.match_score >= 70]
        else:
            for tok in spec.replace(" ", ",").split(","):
                if tok.isdigit():
                    idx = int(tok) - 1
                    if 0 <= idx < len(self.jobs):
                        selected.append(self.jobs[idx])

        if not selected:
            console.print("[yellow]No matching jobs selected.[/]")
            return

        # Ensure core profile fields are populated & filter duplicates
        deduped_selected: List[JobListing] = []
        for job in selected:
            dup = self.db.has_applied(
                job_id=job.id,
                apply_email=job.apply_email,
                company=job.company,
                title=job.title,
            )
            if dup:
                console.print(f"[dim]Skipping duplicate: {job.title} @ {job.company} (already {dup.status})[/]")
                continue
            deduped_selected.append(job)

        if not deduped_selected:
            console.print("[yellow]All selected jobs were already applied to.[/]")
            return
        selected = deduped_selected
        self._ask_missing_for_job(selected[0])

        queue: List[PreparedApplication] = []
        for idx, job in enumerate(selected, start=1):
            console.print(f"[{idx}/{len(selected)}] Preparing PDF & email for [bold]{job.title} @ {job.company}[/]...")
            try:
                prep = self._prepare_application(job, job.apply_email)
                queue.append(prep)
            except Exception as exc:
                console.print(f"   [red]Skipped ({exc})[/]")

        if not queue:
            console.print("[red]No applications could be prepared.[/]")
            return

        mode = "DRY-RUN (saves .eml previews)" if self.config.smtp.dry_run else "LIVE SMTP"
        console.print(f"\nPrepared [bold]{len(queue)}[/] applications (Mailer: [yellow]{mode}[/]).")

        while queue:
            self._print_bulk_queue(queue)
            action = Prompt.ask(
                "Bulk action: [send-all | view | modify | remove | cancel]",
                choices=["send-all", "view", "modify", "remove", "cancel"],
                default="send-all",
            )
            if action == "cancel":
                console.print("[dim]Bulk send cancelled.[/]")
                return
            if action in ("view", "modify", "remove"):
                num_raw = Prompt.ask("Which # in queue?", default="1")
                if not num_raw.isdigit() or not (1 <= int(num_raw) <= len(queue)):
                    console.print("[red]Invalid queue number.[/]")
                    continue
                q_idx = int(num_raw) - 1
                prep = queue[q_idx]
                if action == "remove":
                    queue.pop(q_idx)
                    console.print(f"[dim]Removed #{num_raw}.[/]")
                elif action == "view":
                    self._print_validation_report(prep.report)
                    console.print(f"[bold]To:[/] {prep.to_email or '(none)'}")
                    console.print(f"[bold]Subject:[/] {prep.subject}")
                    console.print(f"[bold]Attachment:[/] {prep.pdf_path}")
                    console.print(Panel(prep.body, title=f"#{num_raw} Email Preview", border_style="cyan"))
                elif action == "modify":
                    self._edit_prepared(prep)
                continue

            # send-all
            for idx, prep in enumerate(queue, start=1):
                placeholders = find_placeholders(f"{prep.subject}\n{prep.body}")
                if placeholders:
                    console.print(f"[{idx}/{len(queue)}] [red]Blocked {prep.job.company}:[/] contains placeholders ({', '.join(placeholders[:3])}).")
                    continue
                if prep.to_email and not prep.report.passed:
                    console.print(f"[{idx}/{len(queue)}] [yellow]Skipped {prep.job.company}:[/] validation {prep.report.total_score}/100. Modify it to fix.")
                    continue
                ok, _status, msg = self._send_prepared(prep)
                color = "green" if ok else "red"
                console.print(f"[{idx}/{len(queue)}] [{color}]{prep.job.company}: {msg}[/]")
                if idx < len(queue) and prep.to_email and self.config.smtp.bulk_delay_seconds > 0:
                    time.sleep(self.config.smtp.bulk_delay_seconds)
            console.print("[bold green]Bulk apply run finished.[/]")
            return

    def cmd_tracker(self) -> None:
        apps = self.db.list_applications()
        if not apps:
            console.print("[dim]No applications recorded yet.[/]")
            return
        tbl = Table(show_header=True, header_style="bold cyan")
        tbl.add_column("ID", justify="right", width=4)
        tbl.add_column("Role", max_width=34)
        tbl.add_column("Company", max_width=20)
        tbl.add_column("Match", justify="right", width=6)
        tbl.add_column("Status", width=10)
        tbl.add_column("Email", max_width=24)
        tbl.add_column("Updated", style="dim", width=16)

        for a in apps:
            tbl.add_row(
                str(a.id),
                a.job_title[:34],
                a.company[:20],
                f"{a.match_score}%",
                a.status,
                a.apply_email or "Web",
                a.updated_at[:16],
            )
        console.print(tbl)

    def cmd_pipeline(self) -> None:
        apps = self.db.list_applications()
        if not apps:
            console.print("[dim]No applications in pipeline yet.[/]")
            return
        stages = ["Saved", "Dry-Run", "Emailed", "Applied", "Interview", "Offer", "Rejected"]
        tbl = Table(title="Application Pipeline", show_header=True, header_style="bold cyan")
        tbl.add_column("Stage", style="bold", width=12)
        tbl.add_column("Count", justify="right", width=7)
        tbl.add_column("Applications")
        for st in stages:
            items = [a for a in apps if a.status == st]
            if not items and st in ("Offer", "Rejected"):
                continue
            summary = ", ".join(f"{a.company} ({a.job_title[:22]})" for a in items[:5])
            if len(items) > 5:
                summary += f" +{len(items) - 5} more"
            tbl.add_row(st, str(len(items)), summary or "[dim]-[/]")
        console.print(tbl)

    def cmd_analytics(self) -> None:
        data = self.db.get_analytics()
        tbl = Table(title="JobKingoAI Analytics", show_header=True, header_style="bold cyan")
        tbl.add_column("Metric", style="bold")
        tbl.add_column("Value", justify="right")
        tbl.add_row("Total Cached Jobs", str(data["total_jobs"]))
        tbl.add_row("High Match Jobs (70%+)", str(data["high_match"]))
        tbl.add_row("Total Applications", str(data["total_apps"]))
        tbl.add_row("Sent / Active", str(data["sent_total"]))
        tbl.add_row("Interviews", str(data["interviews"]))
        tbl.add_row("Offers", str(data["offers"]))
        tbl.add_row("Response Rate", f"{data['response_rate_pct']}%")
        tbl.add_row("Interview Rate", f"{data['interview_rate_pct']}%")
        tbl.add_row("Avg Applied Match Score", f"{data['avg_applied_match_score']}%")
        tbl.add_row("DB Schema Version", f"v{data['schema_version']}")
        console.print(tbl)
        if data["top_matched_skills"]:
            console.print(f"[bold]Top Matched Skills:[/] {', '.join(data['top_matched_skills'])}")

    def cmd_interview(self, num_str: str = "") -> None:
        job = self._get_job_by_num(num_str)
        if not job:
            return
        with console.status(f"Preparing interview kit for {job.title} @ {job.company}..."):
            prep = asyncio.run(generate_interview_prep(self.config.profile, job, self.llm))
        self.db.save_interview_session(job.id, job.title, job.company, prep)
        console.print(Panel(prep["pitch"], title="Tailored 30-Second Pitch", border_style="cyan"))
        console.print("[bold cyan]Technical Questions:[/]")
        for i, q in enumerate(prep["technical_questions"], start=1):
            console.print(f"  {i}. {q}")
        console.print("\n[bold cyan]Behavioral Questions (STAR):[/]")
        for i, q in enumerate(prep["behavioral_questions"], start=1):
            console.print(f"  {i}. {q}")
        console.print(f"\n[bold cyan]System Design:[/] {prep['system_design_prompt']}")

    def cmd_followup(self) -> None:
        cands = self.db.list_followup_candidates(days_old=0)
        if not cands:
            console.print("[dim]No emailed applications found for follow-up.[/]")
            return
        tbl = Table(title="Follow-Up Candidates", show_header=True, header_style="bold cyan")
        tbl.add_column("#", justify="right", width=4)
        tbl.add_column("Company", width=20)
        tbl.add_column("Role", width=28)
        tbl.add_column("Email", width=24)
        tbl.add_column("Status", width=10)
        for idx, a in enumerate(cands, start=1):
            tbl.add_row(str(idx), a.company[:20], a.job_title[:28], a.apply_email, a.status)
        console.print(tbl)
        pick = Prompt.ask("Follow up on which #? (or 'cancel')", default="1")
        if not pick.isdigit() or not (1 <= int(pick) <= len(cands)):
            return
        app = cands[int(pick) - 1]
        subj, body = asyncio.run(draft_followup_email(self.config.profile, app, self.llm))
        console.print(f"[bold]To:[/] {app.apply_email}\n[bold]Subject:[/] {subj}")
        console.print(Panel(body, title="Follow-Up Draft", border_style="cyan"))
        if Confirm.ask("Send this follow-up email?", default=True):
            ok, msg = send_followup_email(self.config.smtp, app, subj, body, self.config.profile, self.db)
            console.print(f"[green]{msg}[/]" if ok else f"[red]{msg}[/]")

    def cmd_web(self) -> None:
        from jobkingoai.web import run_web_server

        console.print("[bold cyan]Launching JobKingoAI Web Dashboard at http://127.0.0.1:8765[/]")
        console.print("[dim]Press Ctrl+C to return to CLI.[/]")
        run_web_server(host="127.0.0.1", port=8765, open_browser=True, config=self.config, db=self.db)
