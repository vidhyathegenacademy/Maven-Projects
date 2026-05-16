"""Streamlit UI for the hybrid-retrieval support bot.

Run: streamlit run app.py

The UI shows the full reasoning trace per query — retrieved docs, similarity
scores, whether the LLM-as-judge was invoked, and the final route (answer vs.
escalate). This makes the confidence policy auditable, which matters for a
support bot where wrong-confident answers cost more than a polite escalation.
"""
from __future__ import annotations

import os
import time

import streamlit as st

st.set_page_config(page_title="CloudSync Pro Support Bot", page_icon="💬", layout="wide")

st.title("CloudSync Pro Support Bot")
st.caption("Hybrid retrieval (BM25 + FAISS) · LangGraph workflow · confidence-based escalation")


# ---------- Sidebar: config + KB stats ----------
with st.sidebar:
    st.header("Configuration")

    if not os.environ.get("OPENAI_API_KEY"):
        key_input = st.text_input(
            "OPENAI_API_KEY",
            type="password",
            help="Set this in your shell before launching, or paste here for this session.",
        )
        if key_input:
            os.environ["OPENAI_API_KEY"] = key_input
    else:
        st.success("OPENAI_API_KEY detected in environment.")

    st.divider()
    st.header("Confidence thresholds")
    st.code("HIGH_CONF = 0.55  →  answer\n0.35 ≤ sim < 0.55  →  LLM judges\nsim < 0.35       →  escalate")

    st.divider()
    st.header("Knowledge base")
    from knowledge_base import load_documents
    docs = load_documents()
    by_source: dict[str, int] = {}
    for d in docs:
        by_source[d.metadata["source"]] = by_source.get(d.metadata["source"], 0) + 1
    for src, n in sorted(by_source.items()):
        st.write(f"**{src}**: {n}")
    st.write(f"**Total**: {len(docs)}")


# ---------- Bot bootstrap (cached) ----------
@st.cache_resource(show_spinner="Loading embeddings and building the graph...")
def get_bot():
    from bot import build_bot
    return build_bot()


if not os.environ.get("OPENAI_API_KEY"):
    st.info("Set OPENAI_API_KEY (sidebar or env) to start querying.")
    st.stop()

bot = get_bot()


# ---------- Conversation state ----------
if "history" not in st.session_state:
    st.session_state.history = []  # list of {role, content, trace?}


def render_trace(trace: dict) -> None:
    """Render the per-query reasoning trace inside an expander."""
    decision = trace.get("decision", "?")
    color = "green" if decision == "answer" else "orange"
    badge = f":{color}-background[**{decision.upper()}**]"
    judge_badge = " · :violet-background[judge used]" if trace.get("judge_used") else ""
    st.markdown(f"{badge}{judge_badge} · top similarity = `{trace.get('top_sim', 0.0):.2f}`")

    scored = trace.get("scored") or []
    if scored:
        st.markdown("**Retrieved context:**")
        for doc, sim in scored:
            with st.expander(f"`{sim:.2f}` · [{doc.metadata['source']}] {doc.metadata['title']}"):
                st.caption(f"id: `{doc.metadata['id']}`")
                st.write(doc.page_content)

    if trace.get("escalation_reason"):
        st.markdown(f"**Escalation reason:** {trace['escalation_reason']}")


# ---------- Render conversation history ----------
for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])
        if turn.get("trace"):
            with st.expander("Show reasoning trace", expanded=False):
                render_trace(turn["trace"])


# ---------- Quick-start sample queries ----------
SAMPLES = [
    "How do I enable two-factor authentication?",
    "My 2FA codes stopped working after I got a new phone",
    "What's the max file size I can upload from the website?",
    "Can CloudSync integrate with Salesforce?",  # should escalate
]

if not st.session_state.history:
    st.markdown("**Try a sample query:**")
    cols = st.columns(len(SAMPLES))
    for col, q in zip(cols, SAMPLES):
        if col.button(q, use_container_width=True):
            st.session_state.pending_query = q
            st.rerun()


# ---------- Input + execution ----------
query = st.chat_input("Ask a CloudSync Pro support question...")
if not query and "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reasoning..."):
            t0 = time.time()
            try:
                result = bot.ask(query)
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()
            elapsed = time.time() - t0

        answer = result.get("answer", "")
        st.write(answer)
        st.caption(f"Responded in {elapsed:.1f}s")
        with st.expander("Show reasoning trace", expanded=False):
            render_trace(result)

        st.session_state.history.append(
            {"role": "assistant", "content": answer, "trace": result}
        )


# ---------- Footer: eval link ----------
with st.sidebar:
    st.divider()
    st.header("Eval")
    st.write("Run the 20-query benchmark from the terminal:")
    st.code("OPENAI_API_KEY=sk-... .venv/bin/python eval.py", language="bash")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()
