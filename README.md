# Multi-Agent Content Creation Pipeline

A Streamlit app that turns a single **topic** into platform-ready content using a
multi-agent pipeline (Strands-style orchestration). One topic → researched brief →
LinkedIn post, Twitter thread, blog post, and YouTube script — each quality-checked
and auto-rewritten if weak.

LLM calls run through a **fallback chain**: **DeepSeek → Gemini (free) → Kimi**.
Each provider is OpenAI-compatible; fallback triggers on errors *and* empty output.

## Architecture

```
                 ┌────────────────────────────────────────────┐
   topic ───────▶│              Orchestrator (Pipeline)         │
   + context     └────────────────────────────────────────────┘
                        │ 1. ResearchAgent (Tavily → brief)
                        ▼
                 ┌───────────── brief ─────────────┐
                 │  2. run in PARALLEL              │
        ┌────────┼────────┬──────────┬─────────────┤
        ▼        ▼        ▼          ▼
   LinkedIn   Twitter    Blog     YouTube
        └────────┴────────┴──────────┴─────────────┐
                        │ 3. QualityCheckAgent       │
                        │    score 1-10, rewrite <7  │
                        ▼
                    Results → 4 tabs + ZIP export
```

Every generation routes through `LLMClient` (DeepSeek → Gemini → Kimi).

## Agents

| Agent | Role |
|-------|------|
| **ResearchAgent** | Tavily search (5 sources) → structured brief (facts, stats, angles). |
| **LinkedInAgent** | 150–200 word post: hook, 3–4 insight paragraphs, CTA, 5 hashtags. |
| **TwitterAgent** | 7–10 tweet numbered thread, each ≤280 chars. |
| **BlogAgent** | 600–800 word SEO markdown: H1, intro, 3 sections, conclusion + CTA. |
| **YouTubeAgent** | 3–5 min spoken script with `[PAUSE]`, `[SHOW GRAPHIC: …]`, `[B-ROLL: …]`. |
| **QualityCheckAgent** | Scores each piece 1–10; rewrites anything below 7. |

## Project structure

```
content-pipeline/
├── streamlit_app.py          # UI: inputs, progress log, tabs, regenerate, ZIP
├── app/
│   ├── export.py             # ZIP bundle builder
│   ├── llm/
│   │   ├── providers.py      # multi-provider fallback client
│   │   └── strands_model.py  # Strands-compatible Model wrapper
│   └── agents/
│       ├── prompts.py        # system prompts
│       ├── research.py       # ResearchAgent + Tavily
│       ├── content_agents.py # 4 content agents + QualityCheck
│       └── orchestrator.py   # Pipeline (research → parallel → QA)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

### 1. Keys

Copy `.env.example` to `.env` and fill in **at least one** LLM key plus Tavily:

```bash
cp .env.example .env
```

- `DEEPSEEK_API_KEY` — https://platform.deepseek.com
- `GEMINI_API_KEY` — https://aistudio.google.com/apikey (free tier)
- `KIMI_API_KEY` — https://platform.moonshot.cn (use `KIMI_BASE_URL=https://api.moonshot.ai/v1` for international)
- `TAVILY_API_KEY` — https://tavily.com (required for research)

### 2a. Run with Docker (recommended)

```bash
docker compose up --build
```

Open http://localhost:8501

### 2b. Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Using the app

1. Enter a **topic** (required) and optional audience / tone / context.
2. Click **Run pipeline** and watch the progress log as each agent activates.
3. Review results in the **LinkedIn / Twitter / Blog / YouTube** tabs. Each tab shows:
   - editable content, live char/word count, QA score
   - a copy affordance (hover the code box)
   - **Regenerate this one** to re-run just that agent
4. **Export all as ZIP** for `.txt` / `.md` files of every piece + the research brief.

## Notes

- The fallback chain skips unconfigured providers automatically — running with
  only a Gemini key works fine.
- Content agents fan out in parallel via a thread pool (Strands parallel-tool
  execution semantics); each call still independently fails over across providers.
