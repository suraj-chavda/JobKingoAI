"""Core data models for JobKingoAI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CandidateProfile:
    """User's job-seeker profile used for matching, resume generation, and auto-apply."""

    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = "Remote"
    headline: str = ""
    summary: str = ""
    skills: List[str] = field(default_factory=list)
    skills_text: str = ""
    target_roles: List[str] = field(default_factory=list)
    experience_years: int = 0
    experience_text: str = ""
    education_text: str = ""
    projects_text: str = ""
    certifications_text: str = ""
    github_url: str = ""
    linkedin_url: str = ""
    portfolio_url: str = ""
    preferred_remote: bool = True
    min_salary: int = 0

    def is_complete(self) -> bool:
        return bool(self.full_name.strip() and (self.skills or self.summary.strip()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CandidateProfile:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class JobListing:
    """Normalized job listing from any aggregated source."""

    id: str
    title: str
    company: str
    location: str = "Remote"
    remote: bool = True
    url: str = ""
    apply_email: str = ""
    source: str = "web"
    published_at: str = ""
    salary: str = ""
    tags: List[str] = field(default_factory=list)
    description: str = ""
    match_score: int = 0
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    ai_notes: str = ""
    normalized_key: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> JobListing:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class MatchResult:
    """Detailed profile-to-job match analysis."""

    score: int
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    summary: str = ""
    tailored_pitch: str = ""
    used_llm: bool = False
    skill_evidence: Dict[str, List[str]] = field(default_factory=dict)
    experience_fit: str = ""
    salary_fit: str = ""


@dataclass
class ApplicationRecord:
    """Tracked job application stored in SQLite."""

    job_id: str
    job_title: str
    company: str
    apply_email: str = ""
    apply_url: str = ""
    match_score: int = 0
    status: str = "Saved"
    resume_path: str = ""
    cover_letter: str = ""
    notes: str = ""
    created_at: str = ""
    updated_at: str = ""
    id: Optional[int] = None


@dataclass
class LLMConfig:
    """BYOK (Bring Your Own Key) LLM configuration."""

    provider: str = "openai"
    api_keys: Dict[str, str] = field(default_factory=dict)
    models: Dict[str, str] = field(default_factory=dict)
    custom_base_url: str = ""
    temperature: float = 0.3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LLMConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class SMTPConfig:
    """SMTP email settings for Auto-Mail & Bulk Apply."""

    host: str = "smtp.gmail.com"
    port: int = 587
    username: str = ""
    password: str = ""
    from_name: str = ""
    use_tls: bool = True
    dry_run: bool = True
    bulk_delay_seconds: float = 2.0

    def is_configured(self) -> bool:
        return bool(self.host.strip() and self.username.strip() and self.password.strip())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SMTPConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)
