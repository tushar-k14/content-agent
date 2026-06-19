"""Offline smoke tests for the pipeline wiring.

No network, no API keys: we monkeypatch the LLM client and Tavily so the
orchestrator, parallel fan-out, QA parsing, and ZIP export are all exercised
end-to-end with deterministic fakes.

Run:  pytest -q          (from the project root)
"""
from __future__ import annotations

import zipfile

import pytest

from app.agents import content_agents, orchestrator, research
from app.export import build_zip


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

FAKE_BRIEF = "## Research Brief: Test\n\n**Summary:** ok\n**Key Facts:**\n- a\n- b"


class FakeModel:
    """Stand-in for FallbackModel.generate, keyed by which prompt it sees."""

    def __init__(self, on_event=None, **_kw):
        self.on_event = on_event or (lambda _m: None)

    def generate(self, system, user, *, temperature=None, max_tokens=None):
        self.on_event("fake.generate")
        if system.startswith("You are ResearchAgent"):
            return FAKE_BRIEF
        if system.startswith("You are QualityCheckAgent"):
            # Echo back a passing score with the original content preserved.
            original = user.split("CONTENT:\n", 1)[1] if "CONTENT:\n" in user else user
            return f"SCORE: 9\n---\n{original}"
        # Any content agent -> tag it so we can assert routing.
        label = system.split(",", 1)[0].replace("You are ", "")
        return f"[{label} OUTPUT]\n{user[:40]}"


@pytest.fixture(autouse=True)
def patch_everything(monkeypatch):
    # Route every FallbackModel construction to FakeModel across all modules.
    monkeypatch.setattr(research, "FallbackModel", FakeModel)
    monkeypatch.setattr(content_agents, "FallbackModel", FakeModel)
    monkeypatch.setattr(orchestrator, "FallbackModel", FakeModel)
    # No network for Tavily.
    monkeypatch.setattr(
        research,
        "tavily_search",
        lambda query, max_results=5: [
            {"title": f"Src {i}", "url": f"http://x/{i}", "content": "snippet"}
            for i in range(max_results)
        ],
    )


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_research_returns_brief():
    out = research.run_research("Test topic", "ctx")
    assert "Research Brief" in out


def test_generate_piece_routes_to_right_agent():
    out = content_agents.generate_piece("linkedin", FAKE_BRIEF)
    assert out.startswith("[LinkedInAgent OUTPUT]")


def test_quality_check_passing_score_keeps_original():
    res = content_agents.quality_check("blog", "ORIGINAL BLOG")
    assert res.score == 9
    assert res.rewritten is False
    assert res.content == "ORIGINAL BLOG"


def test_quality_check_low_score_rewrites():
    # A model that fails the piece and supplies a rewrite.
    class FailingModel(FakeModel):
        def generate(self, system, user, **kw):
            if system.startswith("You are QualityCheckAgent"):
                return "SCORE: 4\n---\nREWRITTEN BETTER VERSION"
            return super().generate(system, user, **kw)

    res = content_agents.quality_check("twitter", "weak thread", model=FailingModel())
    assert res.score == 4
    assert res.rewritten is True
    assert res.content == "REWRITTEN BETTER VERSION"


def test_full_pipeline_produces_all_pieces():
    events = []
    pipe = orchestrator.Pipeline(on_event=events.append)
    results = pipe.run("Small language models", "audience: founders")

    for key in ("linkedin", "twitter", "blog", "youtube"):
        assert key in results
        assert results[key].content
        assert results[key].score == 9  # FakeModel QA passes everything
    assert results["_brief"].content == FAKE_BRIEF
    # Parallel fan-out + QA both logged.
    assert any("parallel" in e for e in events)
    assert any("QualityCheck" in e for e in events)


def test_zip_export_contains_expected_files():
    pipe = orchestrator.Pipeline()
    results = pipe.run("Topic", "")
    data = build_zip(results)

    with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
        names = set(zf.namelist())
    assert {
        "linkedin_post.txt",
        "twitter_thread.txt",
        "blog_post.md",
        "youtube_script.txt",
        "research_brief.md",
    } <= names
