"""Live multi-source job aggregator and company email extractor."""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup

from jobkingoai.logging_config import get_logger
from jobkingoai.models import CandidateProfile, JobListing
from jobkingoai.retry import async_retry

logger = get_logger("jobkingoai.job_fetcher")

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "sentry.io",
    "wixpress.com",
    "remotive.com",
    "arbeitnow.com",
    "jobicy.com",
    "himalayas.app",
}
IGNORED_EMAIL_PREFIXES = ("noreply", "no-reply", "donotreply", "do-not-reply")


def html_to_text(raw_html: str) -> str:
    """Convert HTML job description into clean readable text."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_apply_email(text: str) -> str:
    """Extract the most likely recruiter/company application email from job text."""
    if not text:
        return ""
    matches = EMAIL_REGEX.findall(text)
    for email in matches:
        lower = email.lower()
        local, _, domain = lower.partition("@")
        if domain in IGNORED_EMAIL_DOMAINS:
            continue
        if any(local.startswith(p) for p in IGNORED_EMAIL_PREFIXES):
            continue
        if lower.endswith((".png", ".jpg", ".jpeg", ".svg", ".webp")):
            continue
        return email
    return ""


def normalize_job_key(title: str, company: str) -> str:
    """Create a canonical deduplication key across job boards."""
    t = re.sub(r"\((?:remote|hybrid|onsite|us|eu|global)[^)]*\)", "", title.lower())
    t = re.sub(r"[^a-z0-9]+", " ", t).strip()
    c = re.sub(r"\b(?:inc|llc|ltd|corp|co|gmbh|technologies|labs)\b", "", company.lower())
    c = re.sub(r"[^a-z0-9]+", " ", c).strip()
    return f"{c}::{t}"


def _job_richness(job: JobListing) -> Tuple[int, int, int]:
    return (
        1 if job.apply_email else 0,
        1 if job.salary else 0,
        len(job.description or ""),
    )


def deduplicate_jobs(jobs: List[JobListing]) -> List[JobListing]:
    """Deduplicate jobs across sources, keeping the richest metadata record."""
    best: Dict[str, JobListing] = {}
    for job in jobs:
        key = normalize_job_key(job.title, job.company)
        job.normalized_key = key
        existing = best.get(key)
        if existing is None:
            best[key] = job
            continue
        if _job_richness(job) > _job_richness(existing):
            if not job.apply_email and existing.apply_email:
                job.apply_email = existing.apply_email
            if not job.salary and existing.salary:
                job.salary = existing.salary
            best[key] = job
        else:
            if not existing.apply_email and job.apply_email:
                existing.apply_email = job.apply_email
            if not existing.salary and job.salary:
                existing.salary = job.salary
    return list(best.values())


def _make_id(source: str, raw_id: Any, title: str, company: str) -> str:
    seed = f"{source}:{raw_id}:{title}:{company}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


async def _fetch_remotive(client: httpx.AsyncClient, query: str) -> List[JobListing]:
    params: Dict[str, Any] = {"limit": 100}
    if query.strip():
        params["search"] = query.strip()
    resp = await async_retry(lambda: client.get("https://remotive.com/api/remote-jobs", params=params))
    resp.raise_for_status()
    data = resp.json()
    jobs: List[JobListing] = []
    for item in data.get("jobs", []):
        desc = html_to_text(item.get("description", ""))
        title = str(item.get("title", "Untitled Role")).strip()
        company = str(item.get("company_name", "Unknown Company")).strip()
        jobs.append(
            JobListing(
                id=_make_id("remotive", item.get("id"), title, company),
                title=title,
                company=company,
                location=item.get("candidate_required_location") or "Remote",
                remote=True,
                url=item.get("url", ""),
                apply_email=extract_apply_email(desc),
                source="Remotive",
                published_at=str(item.get("publication_date", ""))[:10],
                salary=item.get("salary") or "",
                tags=[str(t) for t in (item.get("tags") or [])[:8]],
                description=desc,
            )
        )
    return jobs


async def _fetch_arbeitnow(client: httpx.AsyncClient, query: str, pages: int = 3) -> List[JobListing]:
    q = query.strip().lower()
    jobs: List[JobListing] = []
    for page in range(1, pages + 1):
        resp = await async_retry(
            lambda p=page: client.get("https://www.arbeitnow.com/api/job-board-api", params={"page": p})
        )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("data", [])
        if not items:
            break
        for item in items:
            title = str(item.get("title", "Untitled Role")).strip()
            company = str(item.get("company_name", "Unknown Company")).strip()
            desc = html_to_text(item.get("description", ""))
            tags = [str(t) for t in (item.get("tags") or [])[:8]]
            haystack = f"{title} {company} {' '.join(tags)} {desc[:400]}".lower()
            if q and not any(tok in haystack for tok in q.split()):
                continue
            jobs.append(
                JobListing(
                    id=_make_id("arbeitnow", item.get("slug"), title, company),
                    title=title,
                    company=company,
                    location=item.get("location") or ("Remote" if item.get("remote") else "Onsite"),
                    remote=bool(item.get("remote", False)),
                    url=item.get("url", ""),
                    apply_email=extract_apply_email(desc),
                    source="Arbeitnow",
                    published_at=str(item.get("created_at", ""))[:10],
                    salary="",
                    tags=tags,
                    description=desc,
                )
            )
    return jobs


async def _fetch_jobicy(client: httpx.AsyncClient, query: str) -> List[JobListing]:
    params: Dict[str, Any] = {"count": 100}
    if query.strip():
        params["tag"] = query.strip().split()[0]
    resp = await async_retry(lambda: client.get("https://jobicy.com/api/v2/remote-jobs", params=params))
    resp.raise_for_status()
    data = resp.json()
    jobs: List[JobListing] = []
    for item in data.get("jobs", []):
        title = str(item.get("jobTitle", "Untitled Role")).strip()
        company = str(item.get("companyName", "Unknown Company")).strip()
        desc = html_to_text(item.get("jobDescription", "") or item.get("jobExcerpt", ""))
        sal_min = item.get("annualSalaryMin")
        sal_max = item.get("annualSalaryMax")
        currency = item.get("salaryCurrency", "")
        salary = f"{currency} {sal_min}-{sal_max}".strip() if sal_min or sal_max else ""
        industry = item.get("jobIndustry") or []
        tags = [str(t) for t in (industry if isinstance(industry, list) else [industry])][:6]
        jobs.append(
            JobListing(
                id=_make_id("jobicy", item.get("id"), title, company),
                title=title,
                company=company,
                location=item.get("jobGeo") or "Remote",
                remote=True,
                url=item.get("url", ""),
                apply_email=extract_apply_email(desc),
                source="Jobicy",
                published_at=str(item.get("pubDate", ""))[:10],
                salary=salary,
                tags=tags,
                description=desc,
            )
        )
    return jobs


async def _fetch_himalayas(client: httpx.AsyncClient, query: str) -> List[JobListing]:
    q = query.strip().lower()
    jobs: List[JobListing] = []
    for offset in (0, 50):
        resp = await async_retry(
            lambda off=offset: client.get("https://himalayas.app/jobs/api", params={"limit": 50, "offset": off})
        )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("jobs", [])
        if not items:
            break
        for item in items:
            title = str(item.get("title", "Untitled Role")).strip()
            company = str(item.get("companyName", "Unknown Company")).strip()
            desc = html_to_text(item.get("description", "") or item.get("excerpt", ""))
            cats = [str(c) for c in (item.get("categories") or [])[:6]]
            haystack = f"{title} {company} {' '.join(cats)} {desc[:400]}".lower()
            if q and not any(tok in haystack for tok in q.split()):
                continue
            min_sal = item.get("minSalary")
            max_sal = item.get("maxSalary")
            curr = item.get("currency", "USD")
            salary = f"{curr} {min_sal}-{max_sal}".strip() if min_sal or max_sal else ""
            jobs.append(
                JobListing(
                    id=_make_id("himalayas", item.get("guid") or item.get("applicationLink"), title, company),
                    title=title,
                    company=company,
                    location=", ".join(item.get("locationRestrictions") or []) or "Remote",
                    remote=True,
                    url=item.get("applicationLink") or item.get("guid") or "",
                    apply_email=extract_apply_email(desc),
                    source="Himalayas",
                    published_at=str(item.get("pubDate", ""))[:10],
                    salary=salary,
                    tags=cats,
                    description=desc,
                )
            )
    return jobs


async def _fetch_remoteok(client: httpx.AsyncClient, query: str) -> List[JobListing]:
    resp = await async_retry(lambda: client.get("https://remoteok.com/api"))
    resp.raise_for_status()
    data = resp.json()
    q = query.strip().lower()
    jobs: List[JobListing] = []
    for item in data[1:] if isinstance(data, list) and len(data) > 1 else []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("position", "")).strip()
        company = str(item.get("company", "")).strip()
        if not title or not company:
            continue
        desc = html_to_text(item.get("description", ""))
        tags = [str(t) for t in (item.get("tags") or [])[:8]]
        haystack = f"{title} {company} {' '.join(tags)} {desc[:400]}".lower()
        if q and not any(tok in haystack for tok in q.split()):
            continue
        sal_min = item.get("salary_min")
        sal_max = item.get("salary_max")
        salary = f"USD {sal_min}-{sal_max}" if sal_min or sal_max else ""
        jobs.append(
            JobListing(
                id=_make_id("remoteok", item.get("id"), title, company),
                title=title,
                company=company,
                location=item.get("location") or "Remote",
                remote=True,
                url=item.get("url") or item.get("apply_url") or "",
                apply_email=extract_apply_email(desc),
                source="RemoteOK",
                published_at=str(item.get("date", ""))[:10],
                salary=salary,
                tags=tags,
                description=desc,
            )
        )
    return jobs


async def _fetch_weworkremotely(client: httpx.AsyncClient, query: str) -> List[JobListing]:
    resp = await async_retry(lambda: client.get("https://weworkremotely.com/remote-jobs.rss"))
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "xml")
    q = query.strip().lower()
    jobs: List[JobListing] = []
    for item in soup.find_all("item")[:100]:
        raw_title = (item.title.text if item.title else "").strip()
        if ":" in raw_title:
            company, _, title = raw_title.partition(":")
        else:
            company, title = "WeWorkRemotely", raw_title
        company = company.strip()
        title = title.strip() or "Remote Role"
        desc = html_to_text(item.description.text if item.description else "")
        link = (item.link.text if item.link else "").strip()
        region = (item.find("region").text if item.find("region") else "Remote").strip()
        haystack = f"{title} {company} {desc[:400]}".lower()
        if q and not any(tok in haystack for tok in q.split()):
            continue
        jobs.append(
            JobListing(
                id=_make_id("wwr", link or raw_title, title, company),
                title=title,
                company=company,
                location=region or "Remote",
                remote=True,
                url=link,
                apply_email=extract_apply_email(desc),
                source="WeWorkRemotely",
                published_at="",
                salary="",
                tags=[],
                description=desc,
            )
        )
    return jobs


async def _fetch_hn_hiring(client: httpx.AsyncClient, query: str) -> List[JobListing]:
    q_str = f"hiring {query}".strip() if query.strip() else "hiring remote engineer"
    resp = await async_retry(
        lambda: client.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": q_str, "tags": "comment", "hitsPerPage": 80},
        )
    )
    resp.raise_for_status()
    data = resp.json()
    jobs: List[JobListing] = []
    for hit in data.get("hits", []):
        text = html_to_text(hit.get("comment_text", ""))
        email = extract_apply_email(text)
        if not email and "hiring" not in text.lower():
            continue
        first_line = text.splitlines()[0] if text else "Startup Engineering Role"
        segs = [s.strip() for s in first_line.split("|") if s.strip()]
        company = segs[0][:40] if segs else "HN Startup"
        title = segs[1][:60] if len(segs) > 1 else "Software Engineer"
        loc = segs[2][:40] if len(segs) > 2 else ("Remote" if "remote" in text.lower() else "Onsite")
        jobs.append(
            JobListing(
                id=_make_id("hn", hit.get("objectID"), title, company),
                title=title,
                company=company,
                location=loc,
                remote="remote" in text.lower(),
                url=f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}",
                apply_email=email,
                source="HN Hiring",
                published_at=str(hit.get("created_at", ""))[:10],
                salary="",
                tags=[],
                description=text[:2500],
            )
        )
    return jobs


async def enrich_job_emails(jobs: List[JobListing], max_scrape: int = 20) -> None:
    """Concurrently scrape job/career pages for missing recruiter emails."""
    targets = [j for j in jobs if not j.apply_email and j.url.startswith(("http://", "https://"))][:max_scrape]
    if not targets:
        return
    sem = asyncio.Semaphore(8)

    async def _one(j: JobListing) -> None:
        async with sem:
            await scrape_company_contact(j, timeout=5.0)

    await asyncio.gather(*(_one(j) for j in targets), return_exceptions=True)


async def fetch_latest_jobs(
    query: str = "",
    remote_only: bool = False,
    timeout: float = 18.0,
) -> Tuple[List[JobListing], List[str]]:
    """Fetch latest jobs concurrently across 7+ job boards & career feeds."""
    headers = {"User-Agent": "JobKingoAI-CLI/0.1 (+https://github.com/suraj-chavda/JobKingoAI)"}
    warnings: List[str] = []
    all_jobs: List[JobListing] = []

    async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
        fetchers = [
            ("Remotive", _fetch_remotive(client, query)),
            ("Arbeitnow", _fetch_arbeitnow(client, query, pages=3)),
            ("Jobicy", _fetch_jobicy(client, query)),
            ("Himalayas", _fetch_himalayas(client, query)),
            ("RemoteOK", _fetch_remoteok(client, query)),
            ("WeWorkRemotely", _fetch_weworkremotely(client, query)),
            ("HN Hiring", _fetch_hn_hiring(client, query)),
        ]
        results = await asyncio.gather(*(f[1] for f in fetchers), return_exceptions=True)

        for (name, _), res in zip(fetchers, results):
            if isinstance(res, Exception):
                logger.warning(f"{name} fetch failed: {res}")
                warnings.append(f"{name}: {res}")
                continue
            for job in res:
                if remote_only and not job.remote:
                    continue
                dedup_key = normalize_job_key(job.title, job.company)
                job.normalized_key = dedup_key
                all_jobs.append(job)

    deduped = deduplicate_jobs(all_jobs)
    await enrich_job_emails(deduped, max_scrape=20)
    return deduped, warnings


def build_profile_queries(profile: CandidateProfile) -> List[str]:
    """Generate targeted search queries directly from user's roles and top skills."""
    queries: List[str] = []
    for role in profile.target_roles[:2]:
        if role.strip():
            queries.append(role.strip())
    if profile.headline.strip() and profile.headline.strip() not in queries:
        queries.append(profile.headline.strip())
    for skill in profile.skills[:3]:
        if skill.strip() and skill.strip() not in queries:
            queries.append(skill.strip())
    return queries or ["python"]


async def scrape_company_contact(job: JobListing, timeout: float = 8.0) -> Tuple[str, str]:
    """Scrape job.url for a company/recruiter email address or direct apply link.

    Returns (email, direct_apply_url).
    """
    if job.apply_email:
        return job.apply_email, job.url
    if not job.url or not job.url.startswith(("http://", "https://")):
        return "", job.url

    headers = {"User-Agent": "JobKingoAI-CLI/0.1 (+https://github.com/jobkingoai)"}
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
            resp = await client.get(job.url)
            if resp.status_code >= 400:
                return "", job.url
            html = resp.text
    except Exception:
        return "", job.url

    soup = BeautifulSoup(html, "html.parser")
    found_email = ""
    direct_url = job.url

    # 1. Prefer explicit mailto: links
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if href.lower().startswith("mailto:"):
            candidate = href[7:].split("?")[0].strip()
            extracted = extract_apply_email(candidate)
            if extracted:
                found_email = extracted
                break
        if any(ats in href.lower() for ats in ("greenhouse.io", "lever.co", "ashbyhq.com", "workable.com", "wellfound.com")):
            direct_url = href

    # 2. Fallback: scan page text for recruiter/company emails
    if not found_email:
        found_email = extract_apply_email(soup.get_text(separator=" "))

    if found_email:
        job.apply_email = found_email
    if direct_url and direct_url != job.url:
        job.url = direct_url
    return found_email, direct_url


async def fetch_jobs_for_profile(
    profile: CandidateProfile,
    timeout: float = 18.0,
) -> Tuple[List[JobListing], List[str]]:
    """Auto-scrape jobs across boards using queries derived from the user's profile + broad sweep."""
    queries = build_profile_queries(profile)[:4]
    if "" not in queries:
        queries.append("")
    all_warnings: List[str] = []
    merged: List[JobListing] = []
    seen = set()

    results = await asyncio.gather(
        *(fetch_latest_jobs(query=q, remote_only=profile.preferred_remote, timeout=timeout) for q in queries),
        return_exceptions=True,
    )
    for res in results:
        if isinstance(res, Exception):
            all_warnings.append(str(res))
            continue
        jobs, warnings = res
        all_warnings.extend(warnings)
        for j in jobs:
            key = normalize_job_key(j.title, j.company)
            j.normalized_key = key
            if key not in seen:
                seen.add(key)
                merged.append(j)
    return deduplicate_jobs(merged), all_warnings
