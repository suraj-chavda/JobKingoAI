"""Tests for the chat-first natural language router."""

from __future__ import annotations

import pytest

from jobkingoai.chat import route_chat_message


@pytest.mark.asyncio
async def test_chat_natural_language_intents() -> None:
    a1 = await route_chat_message("list out jobs for me")
    assert a1.action == "for_me"

    a2 = await route_chat_message("find fastapi jobs")
    assert a2.action == "search"
    assert "fastapi" in a2.arg

    a3 = await route_chat_message("apply this job 2")
    assert a3.action == "apply"
    assert a3.arg == "2"

    a4 = await route_chat_message("apply all the jobs for me")
    assert a4.action == "bulk"
    assert a4.arg == "top"

    a5 = await route_chat_message("generate my resume for 1")
    assert a5.action == "resume"
    assert a5.arg == "1"

    a6 = await route_chat_message("show my applications")
    assert a6.action == "tracker"

    a7 = await route_chat_message("this is the existing mail hr@acme.ai please manage resume and send")
    assert a7.action == "custom_apply"
    assert a7.custom_email == "hr@acme.ai"


@pytest.mark.asyncio
async def test_chat_unconfigured_llm_explains_setup() -> None:
    res = await route_chat_message("hi")
    assert res.action == "reply"
    assert "/keys" in res.reply
    assert "ollama" in res.reply.lower()


@pytest.mark.asyncio
async def test_chat_uses_llm_with_history_and_profile_updates() -> None:
    class FakeLLM:
        def __init__(self) -> None:
            self.seen_messages = None

        def is_ready(self) -> bool:
            return True

        async def complete(self, prompt: str, system_prompt: str = "", json_mode: bool = False, messages=None) -> str:
            self.seen_messages = messages
            return (
                '{"action": "reply", "arg": "", '
                '"reply": "Nice to meet you, Suraj! I added FastAPI to your skills. What target role do you want?", '
                '"profile_updates": {"full_name": "Suraj", "skills_add": ["FastAPI"]}, '
                '"suggestions": ["Run /for-me to find matching jobs"]}'
            )

    fake = FakeLLM()
    res = await route_chat_message(
        "hi, I am Suraj and I know FastAPI",
        llm_client=fake,  # type: ignore[arg-type]
        history=[{"role": "user", "content": "prev"}, {"role": "assistant", "content": "ok"}],
    )
    assert res.action == "reply"
    assert "Suraj" in res.reply
    assert res.profile_updates["full_name"] == "Suraj"
    assert res.suggestions == ["Run /for-me to find matching jobs"]
    assert fake.seen_messages is not None and len(fake.seen_messages) == 2
