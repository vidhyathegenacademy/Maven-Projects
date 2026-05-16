"""
Streamlit UI for the GraphRAG vs Vector RAG comparison.

Run:
    streamlit run ui.py

What you get:
  - An interactive view of the organizational knowledge graph (pyvis).
  - A question picker (the 6 benchmark questions + a custom field).
  - Side-by-side: what each pipeline retrieved, what each pipeline answered,
    and a recall score against a hand-curated gold set.
  - A toggle that re-colors the graph to highlight what each pipeline touched.
"""

from __future__ import annotations

import os
import tempfile
from typing import Iterable, Set

import streamlit as st
from pyvis.network import Network

from graph_builder import build_graph, node_display_name
from questions import QUESTIONS, score_recall


# ---------- Page config ----------

st.set_page_config(page_title="GraphRAG vs Vector RAG", layout="wide")
st.title("GraphRAG vs Vector RAG")
st.caption(
    "Both pipelines answer the same question about a mock organization. "
    "GraphRAG traverses a knowledge graph; vector RAG retrieves the top-k most "
    "semantically similar chunks. The contrast shows when relationships matter."
)


# ---------- API key check (fail loudly, no fallbacks) ----------

if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "**OPENAI_API_KEY is not set.** This project requires a real LLM. "
        "Set it in your shell (`export OPENAI_API_KEY=sk-...`) or in a `.env` "
        "file at the project root, then restart Streamlit."
    )
    st.stop()


# ---------- Cached resources ----------

@st.cache_resource(show_spinner="Building knowledge graph...")
def _graph():
    return build_graph()


@st.cache_resource(show_spinner="Initializing vector RAG (embedding the knowledge base)...")
def _vector_rag():
    from vector_rag import VectorRAG
    return VectorRAG(k=8)


@st.cache_resource(show_spinner="Initializing GraphRAG pipeline...")
def _graph_rag():
    from graph_rag import GraphRAG
    return GraphRAG(hops=2)


graph = _graph()


# ---------- Colors per node kind ----------

KIND_COLOR = {
    "Person":   "#4C9AFF",
    "Project":  "#36B37E",
    "Skill":    "#9C70F0",
    "Tool":     "#FF8B00",
    "Document": "#F5CD47",
    "Decision": "#F15B50",
}


def render_graph(highlight: Set[str] | None = None, height: int = 520) -> str:
    """Render the full graph as a standalone HTML string with pyvis."""
    highlight = highlight or set()
    net = Network(height=f"{height}px", width="100%", bgcolor="#ffffff",
                  font_color="#222", directed=True, notebook=False)
    net.barnes_hut(gravity=-8000, spring_length=120)

    for nid, attrs in graph.nodes(data=True):
        kind = attrs.get("kind", "?")
        color = KIND_COLOR.get(kind, "#999")
        is_hi = nid in highlight
        size = 28 if is_hi else 16
        border = 4 if is_hi else 1
        title_lines = [f"{kind}: {node_display_name(attrs)}"]
        for k in ("role", "team", "status", "category", "type", "date", "summary", "rationale"):
            if attrs.get(k):
                title_lines.append(f"{k}: {attrs[k]}")
        net.add_node(
            nid,
            label=node_display_name(attrs),
            title="\n".join(title_lines),
            color=color,
            size=size,
            borderWidth=border,
            borderWidthSelected=border + 2,
        )

    for src, dst, key, data in graph.edges(keys=True, data=True):
        rel = data.get("relation", key)
        net.add_edge(src, dst, label=rel, arrows="to", color="#bbb",
                     font={"size": 8, "color": "#888"})

    net.set_options('{"physics": {"stabilization": {"iterations": 200}}}')

    # pyvis writes to disk; we read it back as an HTML string.
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        path = f.name
    net.write_html(path, notebook=False, open_browser=False)
    with open(path, "r") as f:
        html = f.read()
    os.unlink(path)
    return html


def kind_legend() -> str:
    chips = [
        f'<span style="background:{c};color:white;padding:2px 8px;'
        f'border-radius:4px;margin-right:6px;font-size:12px">{k}</span>'
        for k, c in KIND_COLOR.items()
    ]
    return " ".join(chips)


# ---------- Sidebar: question + options ----------

with st.sidebar:
    st.header("Question")
    choice = st.selectbox(
        "Pick a benchmark question",
        options=[q["text"] for q in QUESTIONS] + ["Custom..."],
        index=0,
    )
    if choice == "Custom...":
        query = st.text_area("Your question", height=100,
                             placeholder="Ask anything about the organization...")
        gold: list = []
    else:
        query = choice
        gold = next(q["must_include"] for q in QUESTIONS if q["text"] == choice)
        with st.expander("Why this question", expanded=False):
            st.write(next(q["why"] for q in QUESTIONS if q["text"] == choice))
            st.write(f"**Gold entities ({len(gold)}):** " + ", ".join(gold))

    st.divider()
    run = st.button("Run both pipelines", type="primary", use_container_width=True,
                    disabled=not query.strip())

    st.divider()
    st.markdown("**Graph legend**", help="Node color = entity kind.")
    st.markdown(kind_legend(), unsafe_allow_html=True)
    st.caption(f"Graph has {graph.number_of_nodes()} nodes and "
               f"{graph.number_of_edges()} edges.")


# ---------- Main: graph + results ----------

if not run:
    st.subheader("Knowledge Graph")
    st.caption("Hover a node for details. Drag to rearrange. Pick a question on "
               "the left and click Run to see what each pipeline retrieves.")
    st.components.v1.html(render_graph(), height=560, scrolling=False)
    st.stop()


with st.spinner("Running vector RAG..."):
    v_out = _vector_rag().answer(query)
with st.spinner("Running GraphRAG..."):
    g_out = _graph_rag().answer(query)

v_recall = score_recall(v_out["answer"], gold) if gold else None
g_recall = score_recall(g_out["answer"], gold) if gold else None


# Highlight overlay on the shared graph.
highlight_choice = st.radio(
    "Highlight on the graph:",
    options=["Vector RAG retrieved", "GraphRAG traversed", "Union", "None"],
    index=2, horizontal=True,
)

vector_ids = set(v_out.get("retrieved_ids") or [])
graph_ids = set((g_out.get("subgraph").nodes if g_out.get("subgraph") is not None else []))
if highlight_choice == "Vector RAG retrieved":
    highlight = vector_ids
elif highlight_choice == "GraphRAG traversed":
    highlight = graph_ids
elif highlight_choice == "Union":
    highlight = vector_ids | graph_ids
else:
    highlight = set()

st.components.v1.html(render_graph(highlight=highlight), height=540, scrolling=False)

st.divider()


# ---------- Side-by-side panels ----------

col_v, col_g = st.columns(2, gap="large")

with col_v:
    st.subheader("Vector RAG")
    if v_recall is not None:
        st.metric("Recall vs gold set", f"{v_recall['recall']:.0%}")
        if v_recall["misses"]:
            st.caption(f"Missed: {', '.join(v_recall['misses'])}")
    st.markdown("**Answer**")
    st.write(v_out["answer"])
    with st.expander(f"Retrieved chunks (top {len(v_out['retrieved'])})", expanded=False):
        for chunk in v_out["retrieved"]:
            st.markdown(f"- {chunk}")

with col_g:
    st.subheader("GraphRAG")
    if g_recall is not None:
        st.metric("Recall vs gold set", f"{g_recall['recall']:.0%}")
        if g_recall["misses"]:
            st.caption(f"Missed: {', '.join(g_recall['misses'])}")
    st.markdown("**Answer**")
    st.write(g_out["answer"])
    with st.expander("Pipeline trace", expanded=False):
        st.write(f"**Entity linker used:** `{g_out['linker_used']}`")
        st.write(f"**Seed entities:** {g_out['seed_ids']}")
        st.write(f"**Relation filter:** {g_out['relations']}")
    with st.expander("Graph facts fed to the LLM", expanded=False):
        st.code(g_out["graph_facts"], language="text")
    if g_out["document_snippets"]:
        with st.expander("Document snippets fed to the LLM", expanded=False):
            for snip in g_out["document_snippets"]:
                st.markdown(f"- {snip}")
