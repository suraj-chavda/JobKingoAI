"""Claude-Code-style text-first interactive CLI shell for JobKingoAI."""

from __future__ import annotations

import asyncio
import shlex
import time
import webbrowser
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from jobkingoai import __app_name__, __version__
from jobkingoai.chat import route_chat_message
from jobkingoai.config import AppConfig, PROVIDER_DEFAULTS, mask_secret
from jobkingoai.database import JobDatabase
from jobkingoai.emailer import send_application_email, test_smtp_connection
from jobkingoai.job_fetcher import fetch_jobs_for_profile, fetch_latest_jobs, scrape_company_contact
from jobkingoai.llm import LLMClient
from jobkingoai.matcher import apply_fast_match, compute_ai_match
from jobkingoai.models import ApplicationRecord, JobListing
from jobkingoai.resume_gen import (
    extract_text_from_file,
    generate_cover_letter,
    generate_tailored_resume_markdown,
    parse_resume_to_profile,
    save_resume_bundle,
)
from jobkingoai.validator import ValidationReport, validate_application

console = Console()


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
            ("/resume [#]", "Generate tailored IIT-style B&W PDF resume (for job # or general)"),
            ("/apply <#>", "Auto-apply to a single job (tailor PDF + email company)"),
            ("/bulk <1,2,3 | top>", "Bulk apply to multiple jobs or all 70%+ matches"),
            ("/tracker", "View your applied / emailed / saved jobs and update status"),
            ("/help", "Show this command list"),
            ("/exit", "Quit JobKingoAI"),
        ]
        for cmd, desc in rows:
            tbl.add_row(cmd, desc)
        console.print(tbl)

    def run(self) -> None:
        self.print_header()
        if not self.config.profile.is_complete():
            console.print("[dim]Tip: Run /profile to enter your skills, or /keys to add your LLM API key.[/]")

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
        if cmd in ("help", "?"):
            self.print_help()
        elif cmd == "keys":
            self.cmd_keys()
        elif cmd == "smtp":
            self.cmd_smtp()
        elif cmd == "profile":
            self.cmd_profile()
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
        elif cmd.isdigit():
            self.cmd_view(cmd)
        else:
            # Chat-first natural language routing
            act = asyncio.run(route_chat_message(raw, self.llm))
            dispatch = {
                "for_me": lambda: self.cmd_for_me(),
                "search": lambda: self.cmd_search(act.arg or self.config.default_search_query),
                "jobs": lambda: self.print_jobs_table(),
                "view": lambda: self.cmd_view(act.arg),
                "validate": lambda: self.cmd_validate(act.arg),
                "resume": lambda: self.cmd_resume(act.arg),
                "apply": lambda: self.cmd_apply(act.arg),
                "bulk": lambda: self.cmd_bulk(act.arg),
                "tracker": lambda: self.cmd_tracker(),
                "profile": lambda: self.cmd_profile(),
                "keys": lambda: self.cmd_keys(),
                "smtp": lambda: self.cmd_smtp(),
                "help": lambda: self.print_help(),
            }
            if act.action in dispatch:
                dispatch[act.action]()
            else:
                console.print(act.reply or "Type /help to see commands.")
        return True

    # --- Commands ---

    def cmd_keys(self) -> None:
        console.print("\n[bold cyan]LLM Provider & API Key Setup[/]")
        provider = Prompt.ask(
            "Provider",
            choices=["openai", "gemini", "anthropic", "groq", "ollama", "custom"],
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
        console.print(f"Missing Skills: [magenta]{', '.join(job.missing_skills) or 'None'}[/]\n")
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
        with console.status(f"Generating IIT-style B&W resume PDF for {target}..."):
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

    def cmd_apply(self, num_str: str) -> None:
        job = self._get_job_by_num(num_str)
        if not job:
            return
        console.print(f"\n[bold cyan]Auto-Apply:[/] {job.title} at {job.company}")
        mode = "DRY-RUN (saves .eml preview)" if self.config.smtp.dry_run else "LIVE SMTP"
        console.print(f"Mailer mode: [yellow]{mode}[/]")

        self._ask_missing_for_job(job)
        if not job.apply_email and job.url:
            with console.status("Scraping job page for company email / direct apply URL..."):
                email, url = asyncio.run(scrape_company_contact(job))
                if email:
                    self.db.upsert_jobs([job])
                    console.print(f"[green]Found company email:[/] {email}")
                elif url:
                    console.print(f"[dim]Direct apply URL:[/] {url}")
        to_email = Prompt.ask("Company Email (leave blank to save for web apply)", default=job.apply_email)
        with console.status("Generating tailored PDF resume & cover letter..."):
            md = asyncio.run(generate_tailored_resume_markdown(self.config.profile, job, self.llm))
            pdf_path = save_resume_bundle(
                md,
                candidate_name=self.config.profile.full_name or "candidate",
                company=job.company,
                role=job.title,
            )
            cover = asyncio.run(generate_cover_letter(self.config.profile, job, self.llm))
            subject = f"Application for {job.title} - {self.config.profile.full_name or 'Candidate'}"

        report = validate_application(
            profile=self.config.profile,
            job=job,
            resume_md=md,
            cover_letter=cover,
            subject=subject,
            to_email=to_email.strip() or "web@apply.local",
            pdf_path=pdf_path,
        )
        self._print_validation_report(report)

        console.print(f"[bold]Subject:[/] {subject}")
        console.print(f"[bold]Attachment:[/] {pdf_path}")
        console.print(f"[bold]Body Preview:[/]\n{cover}\n")

        if not report.passed:
            if not Confirm.ask("[red]Validation did not pass.[/] Force-send anyway?", default=False):
                console.print("[dim]Blocked by validation engine. Update profile/email and retry.[/]")
                return
        elif not Confirm.ask("Send application?", default=True):
            console.print("[dim]Cancelled.[/]")
            return

        if to_email.strip():
            ok, msg = send_application_email(
                smtp_cfg=self.config.smtp,
                to_email=to_email.strip(),
                subject=subject,
                body=cover,
                attachment_path=pdf_path,
                candidate_name=self.config.profile.full_name,
                candidate_email=self.config.profile.email,
            )
            status = ("Dry-Run" if self.config.smtp.dry_run else "Emailed") if ok else "Failed"
        else:
            ok, msg = True, "Saved to tracker (no company email; apply via URL)."
            status = "Saved"

        self.db.record_application(
            ApplicationRecord(
                job_id=job.id,
                job_title=job.title,
                company=job.company,
                apply_email=to_email.strip(),
                apply_url=job.url,
                match_score=job.match_score,
                status=status,
                resume_path=str(pdf_path),
                cover_letter=cover,
                notes=msg,
            )
        )
        console.print(f"[green]{msg}[/]" if ok else f"[red]{msg}[/]")

    def cmd_bulk(self, arg_str: str) -> None:
        if not self.jobs:
            console.print("[yellow]No jobs loaded. Run /search <role> first.[/]")
            return
        spec = arg_str.strip() or Prompt.ask("Enter job numbers (e.g. 1,2,3) or 'top' for 70%+", default="top")
        selected: List[JobListing] = []
        if spec.lower() == "top":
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

        console.print(f"Queued [bold]{len(selected)}[/] jobs (Dry-Run={self.config.smtp.dry_run}).")
        if not Confirm.ask("Start Bulk Auto-Apply?", default=True):
            return

        for idx, job in enumerate(selected, start=1):
            console.print(f"[{idx}/{len(selected)}] Tailoring PDF & cover letter for [bold]{job.title} @ {job.company}[/]...")
            md = asyncio.run(generate_tailored_resume_markdown(self.config.profile, job, self.llm))
            pdf_path = save_resume_bundle(
                md,
                candidate_name=self.config.profile.full_name or "candidate",
                company=job.company,
                role=job.title,
            )
            cover = asyncio.run(generate_cover_letter(self.config.profile, job, self.llm))
            subject = f"Application for {job.title} - {self.config.profile.full_name or 'Candidate'}"

            if job.apply_email:
                report = validate_application(
                    profile=self.config.profile,
                    job=job,
                    resume_md=md,
                    cover_letter=cover,
                    subject=subject,
                    to_email=job.apply_email,
                    pdf_path=pdf_path,
                )
                if not report.passed:
                    status = "Blocked"
                    failed_rules = ", ".join(c.name for c in report.checks if c.status == "FAIL")
                    msg = f"Validation blocked ({report.total_score}/100): {failed_rules}"
                else:
                    ok, msg = send_application_email(
                        smtp_cfg=self.config.smtp,
                        to_email=job.apply_email,
                        subject=subject,
                        body=cover,
                        attachment_path=pdf_path,
                        candidate_name=self.config.profile.full_name,
                        candidate_email=self.config.profile.email,
                    )
                    status = ("Dry-Run" if self.config.smtp.dry_run else "Emailed") if ok else "Failed"
            else:
                status = "Saved"
                msg = "No company email; tailored PDF saved."

            self.db.record_application(
                ApplicationRecord(
                    job_id=job.id,
                    job_title=job.title,
                    company=job.company,
                    apply_email=job.apply_email,
                    apply_url=job.url,
                    match_score=job.match_score,
                    status=status,
                    resume_path=str(pdf_path),
                    cover_letter=cover,
                    notes=msg,
                )
            )
            console.print(f"   -> {msg}")
            if idx < len(selected) and self.config.smtp.bulk_delay_seconds > 0:
                time.sleep(self.config.smtp.bulk_delay_seconds)

        console.print(f"[bold green]Completed bulk apply for {len(selected)} jobs.[/]")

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
