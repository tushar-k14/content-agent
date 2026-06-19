"""Multi-Agent Content Creation Pipeline — Streamlit UI.

Run:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from app.agents.content_agents import CONTENT_AGENTS, PieceResult
from app.agents.orchestrator import Pipeline
from app.export import build_zip

load_dotenv()

st.set_page_config(page_title="Content Pipeline", page_icon="✍️", layout="wide")

TAB_KEYS = ["linkedin", "twitter", "blog", "youtube"]


# ----------------------------- helpers --------------------------------------

def _count_label(key: str, text: str) -> str:
    chars = len(text)
    words = len(text.split())
    if key == "twitter":
        tweets = len([b for b in text.split("\n\n") if b.strip()])
        return f"{chars} chars · {words} words · ~{tweets} tweets"
    return f"{chars} chars · {words} words"


def _make_logger():
    """A logger that appends to a session-state list and re-renders live."""
    if "log" not in st.session_state:
        st.session_state.log = []

    def log(msg: str):
        st.session_state.log.append(msg)
        if "log_box" in st.session_state and st.session_state.log_box is not None:
            st.session_state.log_box.code("\n".join(st.session_state.log[-200:]))

    return log


def _configured_providers() -> list[str]:
    keys = {
        "DeepSeek": "DEEPSEEK_API_KEY",
        "Gemini": "GEMINI_API_KEY",
        "Kimi": "KIMI_API_KEY",
    }
    return [name for name, env in keys.items() if os.getenv(env)]


# ----------------------------- sidebar --------------------------------------

st.sidebar.title("✍️ Content Pipeline")
st.sidebar.markdown("Strands-style multi-agent orchestration.")

configured = _configured_providers()
if configured:
    st.sidebar.success("LLM providers active: " + ", ".join(configured))
else:
    st.sidebar.error("No LLM provider key set (DeepSeek/Gemini/Kimi).")
if os.getenv("TAVILY_API_KEY"):
    st.sidebar.success("Tavily research: active")
else:
    st.sidebar.error("TAVILY_API_KEY not set — research will fail.")

st.sidebar.caption("Fallback order: DeepSeek → Gemini → Kimi")


# ----------------------------- inputs ---------------------------------------

st.title("Multi-Agent Content Creation Pipeline")

with st.form("inputs"):
    topic = st.text_input("Topic *", placeholder="e.g. The rise of small language models")
    col1, col2 = st.columns(2)
    with col1:
        audience = st.text_input("Target audience", placeholder="e.g. startup founders")
        tone = st.text_input("Tone", placeholder="e.g. punchy, optimistic")
    with col2:
        context = st.text_area("Additional context", height=104,
                               placeholder="Any extra angle, product link, constraints...")
    submitted = st.form_submit_button("🚀 Run pipeline", type="primary")


def _compose_context() -> str:
    parts = []
    if audience:
        parts.append(f"Target audience: {audience}")
    if tone:
        parts.append(f"Desired tone: {tone}")
    if context:
        parts.append(context)
    return "\n".join(parts)


# ----------------------------- run pipeline ---------------------------------

if submitted:
    if not topic.strip():
        st.error("Please enter a topic.")
    else:
        st.session_state.log = []
        log = _make_logger()
        st.subheader("Progress log")
        st.session_state.log_box = st.empty()
        with st.spinner("Agents working..."):
            try:
                pipeline = Pipeline(on_event=log)
                results = pipeline.run(topic.strip(), _compose_context())
                st.session_state.results = results
                st.session_state.brief = results["_brief"].content
                st.success("Done! See tabs below.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Pipeline failed: {exc}")


# ----------------------------- results tabs ---------------------------------

if "results" in st.session_state:
    results: dict[str, PieceResult] = st.session_state.results

    with st.expander("📋 Research brief"):
        st.markdown(st.session_state.get("brief", ""))

    tabs = st.tabs([CONTENT_AGENTS[k][0] for k in TAB_KEYS])
    for tab, key in zip(tabs, TAB_KEYS):
        with tab:
            piece = results.get(key)
            if not piece:
                st.info("Not generated.")
                continue

            score_badge = f" · QA score: {piece.score}/10" if piece.score is not None else ""
            rew = " · ✏️ rewritten by QA" if piece.rewritten else ""
            st.caption(_count_label(key, piece.content) + score_badge + rew)

            edited = st.text_area(
                "Content (editable)",
                value=piece.content,
                height=400,
                key=f"ta_{key}",
            )
            # Persist edits back so export/recount reflects them.
            piece.content = edited

            c1, c2, _ = st.columns([1, 1, 3])
            with c1:
                if st.button("🔄 Regenerate this one", key=f"regen_{key}"):
                    log = _make_logger()
                    st.session_state.log = []
                    st.session_state.log_box = st.empty()
                    with st.spinner(f"Regenerating {CONTENT_AGENTS[key][0]}..."):
                        try:
                            pipeline = Pipeline(on_event=log)
                            new_piece = pipeline.generate_one(
                                key, st.session_state.brief, with_qa=True
                            )
                            results[key] = new_piece
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Regeneration failed: {exc}")
            with c2:
                st.caption("Copy:")
                st.code(edited, language=None)

    st.divider()
    zip_bytes = build_zip(results)
    st.download_button(
        "⬇️ Export all as ZIP",
        data=zip_bytes,
        file_name="content_bundle.zip",
        mime="application/zip",
        type="primary",
    )
