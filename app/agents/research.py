"""ResearchAgent — gathers sources via Tavily, returns a structured brief."""
from __future__ import annotations

import os
from typing import Callable, Optional

import httpx

from ..llm.strands_model import FallbackModel
from . import prompts

TAVILY_URL = "https://api.tavily.com/search"


def tavily_search(query: str, max_results: int = 5) -> list[dict]:
    """Fetch sources from Tavily. Returns a list of {title, url, content}.

    Raises a clear error if TAVILY_API_KEY is missing so the UI can surface it.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set — cannot run research.")

    resp = httpx.post(
        TAVILY_URL,
        json={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_answer": False,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    return [
        {
            "title": r.get("title", "Untitled"),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
        }
        for r in results[:max_results]
    ]


def _format_sources(sources: list[dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, 1):
        blocks.append(
            f"[Source {i}] {s['title']}\nURL: {s['url']}\nSnippet: {s['content']}"
        )
    return "\n\n".join(blocks)


def run_research(
    topic: str,
    context: str = "",
    *,
    model: Optional[FallbackModel] = None,
    on_event: Optional[Callable[[str], None]] = None,
) -> str:
    """Run the ResearchAgent tool: search + synthesize a structured brief."""
    emit = on_event or (lambda _m: None)
    model = model or FallbackModel(on_event=on_event)

    emit("ResearchAgent: searching Tavily for 5 sources...")
    sources = tavily_search(topic, max_results=5)
    emit(f"ResearchAgent: gathered {len(sources)} sources, synthesizing brief...")

    user_msg = (
        f"TOPIC: {topic}\n"
        f"CONTEXT: {context or '(none provided)'}\n\n"
        f"SOURCES:\n{_format_sources(sources)}"
    )
    brief = model.generate(prompts.RESEARCH, user_msg, max_tokens=1500)
    emit("ResearchAgent: brief ready.")
    return brief
