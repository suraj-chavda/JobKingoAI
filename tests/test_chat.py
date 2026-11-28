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
