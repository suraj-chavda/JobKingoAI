"""Unified BYOK multi-provider LLM client (OpenAI, Gemini, Anthropic, Groq, Ollama, Custom)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import httpx

from jobkingoai.config import AppConfig


class LLMError(RuntimeError):
    """Raised when an LLM request fails or configuration is missing."""


class LLMClient:
    """Async multi-provider LLM client using lightweight REST calls."""

    def __init__(self, config: AppConfig, timeout: float = 60.0) -> None:
        self.config = config
        self.timeout = timeout

    def is_ready(self) -> bool:
        prov = self.config.llm.provider.lower()
        if prov == "ollama":
            return True
        return bool(self.config.active_api_key(prov))

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful AI career and job-search assistant.",
        json_mode: bool = False,
    ) -> str:
        """Send a completion request to the configured LLM provider."""
        prov = self.config.llm.provider.lower()
        model = self.config.active_model(prov)
        api_key = self.config.active_api_key(prov)
        temp = self.config.llm.temperature

        if prov != "ollama" and not api_key:
            raise LLMError(
                f"No API key configured for '{prov}'. Open Settings (7) or run `jobkingoai config`."
            )

        if prov in ("openai", "groq", "ollama", "custom"):
            return await self._openai_compatible(
                prov=prov,
                model=model,
                api_key=api_key,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temp,
                json_mode=json_mode,
            )
        if prov == "gemini":
            return await self._gemini(
                model=model,
                api_key=api_key,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temp,
                json_mode=json_mode,
            )
        if prov == "anthropic":
            return await self._anthropic(
                model=model,
                api_key=api_key,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temp,
            )
        raise LLMError(f"Unsupported LLM provider: {prov}")

    async def test_connection(self) -> Tuple[bool, str]:
        """Verify the active provider, model, and API key with a tiny prompt."""
        try:
            reply = await self.complete(
                prompt="Reply with exactly the word: READY",
                system_prompt="You are a connectivity test.",
            )
            return True, f"Connected ({self.config.llm.provider}/{self.config.active_model()}): {reply.strip()[:40]}"
        except Exception as exc:
            return False, str(exc)

    async def _openai_compatible(
        self,
        prov: str,
        model: str,
        api_key: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        base_urls = {
            "openai": "https://api.openai.com/v1",
            "groq": "https://api.groq.com/openai/v1",
            "ollama": "http://localhost:11434/v1",
            "custom": self.config.llm.custom_base_url.rstrip("/") or "https://api.openai.com/v1",
        }
        url = f"{base_urls[prov]}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if json_mode and prov in ("openai", "groq"):
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise LLMError(f"{prov} API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        try:
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected {prov} response format: {data}") from exc

    async def _gemini(
        self,
        model: str,
        api_key: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={api_key}"
        )
        gen_config: Dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code >= 400:
            raise LLMError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Gemini response format: {data}") from exc

    async def _anthropic(
        self,
        model: str,
        api_key: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
    ) -> str:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": 4096,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": prompt}],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise LLMError(f"Anthropic API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        try:
            blocks = data["content"]
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected Anthropic response format: {data}") from exc
