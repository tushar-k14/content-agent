"""OrchestratorAgent — coordinates the full pipeline.

Flow:
  1. ResearchAgent  (Tavily search -> structured brief)
  2. The 4 content agents run IN PARALLEL (mirrors Strands parallel tool execution)
  3. QualityCheckAgent scores each piece 1-10, rewrites anything < 7
  4. Assemble results

A thread pool gives us true parallel fan-out across the 4 content agents; each
agent's generation still routes through the DeepSeek->Gemini->Kimi fallback chain.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

from ..llm.strands_model import FallbackModel
from .content_agents import CONTENT_AGENTS, PieceResult, generate_piece, quality_check
from .research import run_research


class Pipeline:
    def __init__(self, on_event: Optional[Callable[[str], None]] = None):
        self.on_event = on_event or (lambda _m: None)

    def _model(self) -> FallbackModel:
        # Fresh model per call so the on_event log stays wired; clients are cheap.
        return FallbackModel(on_event=self.on_event)

    # --- individual steps (also reused by the UI's "Regenerate this one") ---

    def research(self, topic: str, context: str = "") -> str:
        return run_research(topic, context, model=self._model(), on_event=self.on_event)

    def generate_one(self, key: str, brief: str, *, with_qa: bool = True) -> PieceResult:
        raw = generate_piece(key, brief, model=self._model(), on_event=self.on_event)
        if with_qa:
            return quality_check(key, raw, model=self._model(), on_event=self.on_event)
        label = CONTENT_AGENTS[key][0]
        return PieceResult(key=key, label=label, content=raw)

    # --- full run ---

    def run(self, topic: str, context: str = "") -> dict[str, PieceResult]:
        self.on_event("Orchestrator: starting pipeline.")
        brief = self.research(topic, context)

        self.on_event("Orchestrator: launching 4 content agents in parallel...")
        raw_pieces: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=len(CONTENT_AGENTS)) as pool:
            futures = {
                pool.submit(
                    generate_piece, key, brief, model=self._model(), on_event=self.on_event
                ): key
                for key in CONTENT_AGENTS
            }
            for fut in as_completed(futures):
                key = futures[fut]
                raw_pieces[key] = fut.result()

        self.on_event("Orchestrator: running QualityCheck pass on all pieces...")
        results: dict[str, PieceResult] = {}
        with ThreadPoolExecutor(max_workers=len(CONTENT_AGENTS)) as pool:
            futures = {
                pool.submit(
                    quality_check, key, raw_pieces[key],
                    model=self._model(), on_event=self.on_event
                ): key
                for key in CONTENT_AGENTS
            }
            for fut in as_completed(futures):
                key = futures[fut]
                results[key] = fut.result()

        # Stable ordering for the UI tabs.
        ordered = {k: results[k] for k in CONTENT_AGENTS if k in results}
        self.on_event("Orchestrator: pipeline complete.")
        # Attach the brief for export/debugging.
        ordered["_brief"] = PieceResult(key="_brief", label="Research Brief", content=brief)
        return ordered
