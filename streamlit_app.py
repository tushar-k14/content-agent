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

# Initialize session-state keys unconditionally so every re-run is safe.
if "log" not in st.session_state:
    st.session_state.log: list[str] = []


# ----------------------------- helpers --------------------------------------

def _count_label(key: str, text: str) -> str:
    chars = len(text)
    words = len(text.split())
    if key == "twitter":
        tweets = len([b for b in text.split("\n\n") if b.strip()])
        return f"{chars} chars · {words} words · ~{tweets} tweets"
    return f"{chars} chars · {words} words"


def _make_logger() -> tuple[list[str], callable]:
    """Return (buffer, log_fn).

    log_fn only appends to a plain Python list — never touches st.session_state.
    This makes it safe to call from ThreadPoolExecutor worker threads, which crash
    if they access Streamlit's session state proxy.
    After the pipeline finishes (back on the main thread) copy the buffer into
    st.session_state and render.
    """
    buf: list[str] = []

    def log(msg: str) -> None:
        buf.append(msg)  # list.append is thread-safe in CPython (GIL)

    return buf, log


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
        buf, log = _make_logger()
        log_placeholder = st.empty()
        with st.spinner("Agents working..."):
            exc_caught = None
            try:
                pipeline = Pipeline(on_event=log)
                results = pipeline.run(topic.strip(), _compose_context())
                st.session_state.results = results
                st.session_state.brief = results["_brief"].content
            except Exception as exc:  # noqa: BLE001
                exc_caught = exc
        # Back on main thread — safe to write to session state and render.
        st.session_state.log = buf
        if buf:
            st.subheader("Progress log")
            st.code("\n".join(buf))
        if exc_caught:
            st.error(f"Pipeline failed: {exc_caught}")
        else:
            st.success("Done! See tabs below.")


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
                    buf, log = _make_logger()
                    with st.spinner(f"Regenerating {CONTENT_AGENTS[key][0]}..."):
                        exc_caught = None
                        try:
                            pipeline = Pipeline(on_event=log)
                            new_piece = pipeline.generate_one(
                                key, st.session_state.brief, with_qa=True
                            )
                            results[key] = new_piece
                        except Exception as exc:  # noqa: BLE001
                            exc_caught = exc
                    # Back on main thread — safe to touch session state.
                    st.session_state.log = buf
                    if exc_caught:
                        st.error(f"Regeneration failed: {exc_caught}")
                    else:
                        st.rerun()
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
