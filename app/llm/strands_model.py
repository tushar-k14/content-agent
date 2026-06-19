"""A Strands-compatible Model backed by our multi-provider fallback LLMClient.

Strands ships native providers for Bedrock/Anthropic/OpenAI/etc., but DeepSeek,
Gemini and Kimi are not first-class. Rather than hard-wiring a single OpenAI
base_url (which would lose the fallback chain), we implement Strands' Model
interface and delegate generation to LLMClient, preserving DeepSeek->Gemini->Kimi
failover including on empty output.

We keep the surface minimal: the agents in this project use single-shot
system+user prompts (no native tool-calling inside specialists), so we implement
text generation and let the orchestrator handle agents-as-tools composition.
"""
from __future__ import annotations

from typing import Callable, Optional

from .providers import LLMClient


class FallbackModel:
    """Lightweight model adapter exposing a ``generate`` used by our agents.

    This intentionally mirrors how a Strands ``Model`` is consumed by an Agent:
    given a system prompt and a user message, return text. The orchestrator
    composes agents as tools manually so we retain full control over parallel
    execution (Strands' parallel tool execution semantics) while still routing
    every token through the provider fallback chain.
    """

    def __init__(
        self,
        on_event: Optional[Callable[[str], None]] = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        self._client = LLMClient(on_event=on_event)
        self._temperature = temperature
        self._max_tokens = max_tokens

    def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        return self._client.chat(
            system=system,
            user=user,
            temperature=self._temperature if temperature is None else temperature,
            max_tokens=self._max_tokens if max_tokens is None else max_tokens,
        )
