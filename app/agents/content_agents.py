"""The 4 content specialist agents + QualityCheckAgent.

Each "agent" is exposed as a callable tool the orchestrator invokes. They share
the FallbackModel so every generation goes through the DeepSeek->Gemini->Kimi chain.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from ..llm.strands_model import FallbackModel
from . import prompts

# Platform registry: key -> (label, system prompt, suggested max_tokens, temperature)
CONTENT_AGENTS: dict[str, tuple[str, str, int, float]] = {
    "linkedin": ("LinkedIn", prompts.LINKEDIN, 800, 0.75),
    "twitter": ("Twitter", prompts.TWITTER, 1200, 0.8),
    "blog": ("Blog", prompts.BLOG, 2200, 0.7),
    "youtube": ("YouTube Script", prompts.YOUTUBE, 2000, 0.8),
}


@dataclass
class PieceResult:
    key: str
    label: str
    content: str
    score: Optional[int] = None
    rewritten: bool = False


def generate_piece(
    key: str,
    brief: str,
    *,
    model: Optional[FallbackModel] = None,
    on_event: Optional[Callable[[str], None]] = None,
) -> str:
    """Run a single content agent from the brief. Returns raw content."""
    if key not in CONTENT_AGENTS:
        raise KeyError(f"Unknown content agent: {key}")
    label, system, max_tokens, temp = CONTENT_AGENTS[key]
    emit = on_event or (lambda _m: None)
    model = model or FallbackModel(on_event=on_event)

    emit(f"{label}Agent: writing...")
    out = model.generate(system, f"RESEARCH BRIEF:\n\n{brief}",
                         temperature=temp, max_tokens=max_tokens)
    emit(f"{label}Agent: done.")
    return out


_SCORE_RE = re.compile(r"SCORE:\s*(\d+)", re.IGNORECASE)


def quality_check(
    key: str,
    content: str,
    *,
    model: Optional[FallbackModel] = None,
    on_event: Optional[Callable[[str], None]] = None,
) -> PieceResult:
    """Score a piece 1-10; rewrite if < 7. Returns a PieceResult."""
    label = CONTENT_AGENTS[key][0]
    emit = on_event or (lambda _m: None)
    model = model or FallbackModel(on_event=on_event)

    emit(f"QualityCheckAgent: scoring {label}...")
    user_msg = f"PLATFORM: {label}\n\nCONTENT:\n{content}"
    raw = model.generate(prompts.QUALITY_CHECK, user_msg, temperature=0.4, max_tokens=2200)

    score: Optional[int] = None
    m = _SCORE_RE.search(raw)
    if m:
        score = int(m.group(1))

    # Split off everything after the first '---' divider as the final content.
    final = content
    rewritten = False
    if "---" in raw:
        after = raw.split("---", 1)[1].strip()
        if after:
            final = after
            # Only count as a rewrite if the QA actually changed the content.
            rewritten = score is not None and score < 7 and after != content.strip()
    if score is not None and score >= 7:
        final = content  # keep original verbatim on a passing score

    emit(f"QualityCheckAgent: {label} scored {score}{' (rewritten)' if rewritten else ''}.")
    return PieceResult(key=key, label=label, content=final, score=score, rewritten=rewritten)
