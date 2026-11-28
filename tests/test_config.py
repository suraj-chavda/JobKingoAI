"""Tests for configuration persistence and secret masking."""

from __future__ import annotations

from pathlib import Path

from jobkingoai.config import AppConfig, mask_secret


def test_config_save_and_load(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JOBKINGOAI_HOME", str(tmp_path))
    cfg = AppConfig()
    cfg.profile.full_name = "Ada Lovelace"
    cfg.profile.skills = ["Python", "Math", "Algorithms"]
    cfg.llm.provider = "gemini"
    cfg.llm.api_keys["gemini"] = "AIzaSyTestKey123456"
    cfg.smtp.username = "ada@example.com"
    cfg.smtp.dry_run = True

    saved_path = cfg.save()
    assert saved_path.exists()

    loaded = AppConfig.load()
    assert loaded.profile.full_name == "Ada Lovelace"
    assert loaded.profile.skills == ["Python", "Math", "Algorithms"]
    assert loaded.llm.provider == "gemini"
    assert loaded.active_api_key("gemini") == "AIzaSyTestKey123456"
    assert loaded.smtp.username == "ada@example.com"
    assert loaded.smtp.dry_run is True


def test_mask_secret() -> None:
    assert mask_secret("") == "(not set)"
    assert mask_secret("abcd") == "••••cd"
    assert mask_secret("sk-1234567890abcdef") == "sk-1••••cdef"
