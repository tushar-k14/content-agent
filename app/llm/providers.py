"""Multi-provider LLM client with automatic fallback.

Primary:  DeepSeek
Fallback: Google Gemini (free tier) -> Moonshot Kimi

All three providers expose an OpenAI-compatible chat-completions API, so a single
OpenAI client works for each — we only swap base_url / api_key / model.

Fallback triggers on BOTH transport errors AND empty/garbage output.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    model: str
    api_key_env: str

    @property
    def api_key(self) -> Optional[str]:
        return os.getenv(self.api_key_env)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


# Ordered fallback chain. First configured + working provider wins per call.
PROVIDERS: list[Provider] = [
    Provider(
        name="deepseek",
        base_url="https://api.deepseek.com",
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key_env="DEEPSEEK_API_KEY",
    ),
    Provider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        api_key_env="GEMINI_API_KEY",
    ),
    Provider(
        name="kimi",
        # Moonshot: .cn for mainland keys, .ai for international. Override via env.
        base_url=os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1"),
        model=os.getenv("KIMI_MODEL", "moonshot-v1-8k"),
        api_key_env="KIMI_API_KEY",
    ),
]


class AllProvidersFailedError(RuntimeError):
    pass


def _is_empty(text: Optional[str]) -> bool:
    return text is None or not text.strip()


class LLMClient:
    """Calls providers in fallback order until one returns non-empty content.

    Pass an optional ``on_event`` callback (msg: str) to surface provider
    attempts/fallbacks to a UI progress log.
    """

    def __init__(self, on_event: Optional[Callable[[str], None]] = None):
        self._on_event = on_event or (lambda _msg: None)
        self._clients: dict[str, OpenAI] = {}

    def _client(self, p: Provider) -> OpenAI:
        if p.name not in self._clients:
            self._clients[p.name] = OpenAI(api_key=p.api_key, base_url=p.base_url)
        return self._clients[p.name]

    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        configured = [p for p in PROVIDERS if p.configured]
        if not configured:
            raise AllProvidersFailedError(
                "No LLM provider configured. Set DEEPSEEK_API_KEY, GEMINI_API_KEY, "
                "or KIMI_API_KEY in your environment / .env file."
            )

        last_err: Optional[Exception] = None
        for p in configured:
            try:
                self._on_event(f"-> trying provider: {p.name} ({p.model})")
                resp = self._client(p).chat.completions.create(
                    model=p.model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                content = resp.choices[0].message.content if resp.choices else None
                if _is_empty(content):
                    self._on_event(f"   {p.name} returned empty output, falling through")
                    last_err = AllProvidersFailedError(f"{p.name} empty output")
                    continue
                self._on_event(f"   {p.name} ok")
                return content.strip()
            except Exception as exc:  # noqa: BLE001 - any failure -> next provider
                logger.warning("Provider %s failed: %s", p.name, exc)
                self._on_event(f"   {p.name} failed ({type(exc).__name__}), falling through")
                last_err = exc
                continue

        raise AllProvidersFailedError(
            f"All providers failed. Last error: {last_err}"
        ) from last_err
