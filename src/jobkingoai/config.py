"""Cross-platform configuration management for JobKingoAI."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from platformdirs import user_data_dir

from jobkingoai.models import CandidateProfile, LLMConfig, SMTPConfig

PROVIDER_DEFAULTS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-3-5-sonnet-latest",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "openai/gpt-4o-mini",
    "ollama": "llama3.2",
    "custom": "gpt-4o-mini",
}

PROVIDER_ENV_VARS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def get_project_root() -> Optional[Path]:
    """Return the JobKingoAI project root when running from a local workspace."""
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() or (cwd / "src" / "jobkingoai").exists():
        return cwd
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "pyproject.toml").exists() and (pkg_root / "src" / "jobkingoai").exists():
        return pkg_root
    return None


def get_app_dir() -> Path:
    """Return cross-platform JobKingoAI data/config directory (project .jobkingoai/ when in workspace)."""
    override = os.environ.get("JOBKINGOAI_HOME")
    if override:
        base = Path(override).expanduser()
    else:
        proj = get_project_root()
        if proj is not None:
            base = proj / ".jobkingoai"
        else:
            base = Path(user_data_dir("jobkingoai", appauthor=False))
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_resumes_dir() -> Path:
    """Return directory where generated PDF/Markdown resumes are stored."""
    if os.environ.get("JOBKINGOAI_HOME"):
        resumes_dir = get_app_dir() / "resumes"
    else:
        proj = get_project_root()
        resumes_dir = (proj / "resumes") if proj is not None else (get_app_dir() / "resumes")
    resumes_dir.mkdir(parents=True, exist_ok=True)
    return resumes_dir


def get_outbox_dir() -> Path:
    """Return directory where Dry-Run email previews are saved."""
    outbox_dir = get_app_dir() / "outbox"
    outbox_dir.mkdir(parents=True, exist_ok=True)
    return outbox_dir


def mask_secret(secret: str) -> str:
    """Mask an API key or password for safe display in the UI."""
    if not secret:
        return "(not set)"
    if len(secret) <= 8:
        return "••••" + secret[-2:]
    return f"{secret[:4]}••••{secret[-4:]}"


@dataclass
class AppConfig:
    """Top-level persisted application configuration."""

    profile: CandidateProfile = field(default_factory=CandidateProfile)
    llm: LLMConfig = field(default_factory=LLMConfig)
    smtp: SMTPConfig = field(default_factory=SMTPConfig)
    default_search_query: str = "python"
    min_match_score: int = 0

    @classmethod
    def config_path(cls) -> Path:
        return get_app_dir() / "config.json"

    def active_api_key(self, provider: Optional[str] = None) -> str:
        """Return API key for the active (or specified) provider, checking env fallback."""
        prov = (provider or self.llm.provider).lower()
        key = self.llm.api_keys.get(prov, "").strip()
        if key:
            return key
        env_var = PROVIDER_ENV_VARS.get(prov)
        if env_var:
            return os.environ.get(env_var, "").strip()
        return ""

    def active_model(self, provider: Optional[str] = None) -> str:
        """Return model name for the active (or specified) provider."""
        prov = (provider or self.llm.provider).lower()
        model = self.llm.models.get(prov, "").strip()
        return model or PROVIDER_DEFAULTS.get(prov, "gpt-4o-mini")

    def save(self) -> Path:
        """Persist configuration to disk with restricted permissions on POSIX."""
        path = self.config_path()
        payload = {
            "profile": self.profile.to_dict(),
            "llm": self.llm.to_dict(),
            "smtp": self.smtp.to_dict(),
            "default_search_query": self.default_search_query,
            "min_match_score": self.min_match_score,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if os.name != "nt":
            try:
                os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
        return path

    @classmethod
    def load(cls) -> AppConfig:
        """Load configuration from disk, applying environment overrides if unset."""
        path = cls.config_path()
        cfg = cls()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if "profile" in raw and isinstance(raw["profile"], dict):
                    cfg.profile = CandidateProfile.from_dict(raw["profile"])
                if "llm" in raw and isinstance(raw["llm"], dict):
                    cfg.llm = LLMConfig.from_dict(raw["llm"])
                if "smtp" in raw and isinstance(raw["smtp"], dict):
                    cfg.smtp = SMTPConfig.from_dict(raw["smtp"])
                cfg.default_search_query = str(raw.get("default_search_query", "python"))
                cfg.min_match_score = int(raw.get("min_match_score", 0))
            except (json.JSONDecodeError, OSError, ValueError):
                pass

        # Env fallbacks for SMTP if not set in config
        if not cfg.smtp.username and os.environ.get("JOBKINGOAI_SMTP_USER"):
            cfg.smtp.username = os.environ["JOBKINGOAI_SMTP_USER"]
        if not cfg.smtp.password and os.environ.get("JOBKINGOAI_SMTP_PASSWORD"):
            cfg.smtp.password = os.environ["JOBKINGOAI_SMTP_PASSWORD"]
        if os.environ.get("JOBKINGOAI_SMTP_HOST"):
            cfg.smtp.host = os.environ["JOBKINGOAI_SMTP_HOST"]
        if os.environ.get("JOBKINGOAI_SMTP_PORT"):
            try:
                cfg.smtp.port = int(os.environ["JOBKINGOAI_SMTP_PORT"])
            except ValueError:
                pass
        return cfg
