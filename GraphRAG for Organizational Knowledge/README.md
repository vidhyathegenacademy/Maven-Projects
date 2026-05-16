# GraphRAG for Organizational Knowledge

Model a team's knowledge — people, projects, skills, tools, documents, and
decisions — as a graph, then use **GraphRAG** to answer questions that
traditional vector RAG fumbles. The repo runs both pipelines on the same
questions and scores them against a hand-curated gold set so you can see
exactly where each approach wins.

Built with **LangChain**, **LangGraph**, **NetworkX**, **FAISS**, and a
**Streamlit UI** with an interactive graph view.

> Requires an `OPENAI_API_KEY` — there are no offline fallbacks.

---

## What's in here

```
mock_data.py          → 32 nodes, 48 edges of fake org data
graph_builder.py      → NetworkX graph + entity linkers + subgraph helpers
vector_rag.py         → Baseline: flatten everything → FAISS → top-k → LLM
graph_rag.py          → LangGraph DAG: link → expand → attach docs → generate
questions.py          → 6 benchmark questions + gold-standard entity sets
compare.py            → CLI: run both pipelines, print recall table
ui.py                 → Streamlit app with interactive pyvis graph
llm.py                → OpenAI factories (LLM + embeddings)
```

---

## Architecture

```
                         ┌─────────────────────────────┐
                         │   Mock Org Data             │
                         │   People · Projects · Skills │
                         │   Tools · Docs · Decisions   │
                         └────────────┬────────────────┘
                                      │
                ┌─────────────────────┴──────────────────────┐
                │                                            │
                ▼                                            ▼
    ┌────────────────────────┐                  ┌────────────────────────┐
    │ NetworkX MultiDiGraph  │                  │ Flatten nodes →        │
    │ (graph_builder.py)     │                  │ FAISS embedding index  │
    └───────────┬────────────┘                  │ (vector_rag.py)        │
                │                               └────────────┬───────────┘
                ▼                                            │
   ┌────────────────────────────────────┐                    │
   │  GraphRAG (LangGraph DAG)          │                    │
   │                                    │                    │
   │   link_entities (LLM)              │                    │
   │       │                            │                    │
   │       ▼ (empty?)                   │                    │
   │   heuristic_fallback ──┐           │                    │
   │       │                │           │                    │
   │       ▼                ▼           │                    │
   │   expand_subgraph (k-hop BFS)      │                    │
   │       │                            │                    │
   │       ▼                            │                    │
   │   attach_documents                 │                    │
   │       │                            │                    │
   │       ▼                            │                    │
   │   generate ────────────► answer    │                    │
   └────────────────────────────────────┘                    │
                │                                            │
                │                                            ▼
                │                              ┌─────────────────────────┐
                │                              │  Vector RAG             │
                │                              │  top-k cosine sim → LLM │
                │                              └────────────┬────────────┘
                │                                           │
                └───────────►  compare.py / ui.py  ◄────────┘
                                    │
                            recall-scored side-by-side
```

### Graph schema

```
Person ──WORKED_ON──► Project ──USED_TOOL──► Tool
   ├──AUTHORED──► Document ──ABOUT──► Project
   ├──HAS_SKILL──► Skill
   └──APPROVED──► Decision ──DECISION_FOR──► Project
```

---

## Quick start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...      # required

# Option A: interactive UI (recommended)
streamlit run ui.py

# Option B: CLI comparison with recall table
python compare.py
```

The UI lets you:
- Browse the full knowledge graph (drag, zoom, hover for details).
- Pick one of 6 benchmark questions (or type your own).
- See what vector RAG retrieved vs what GraphRAG traversed, with both
  highlighted on the same graph.
- Read both answers side-by-side with a recall score against the gold set.

---

## How each pipeline works (in one paragraph each)

**Vector RAG.** Every node — every person, project, tool, etc. — is flattened
into a one-sentence chunk. Those chunks are embedded with OpenAI embeddings
and stored in FAISS. At query time, we embed the question and pull the top-k
most cosine-similar chunks, then feed them to the LLM as context. Simple,
fast, great at "find me text that resembles this question."

**GraphRAG.** A LangGraph DAG. First, an LLM extracts which **entities** and
**relation types** the question is about (using structured output). Those
entity names are fuzzy-matched to node IDs. If the LLM linker finds nothing,
a regex/topic-map fallback kicks in (this is what the LangGraph conditional
edge is for). Then we do a 2-hop BFS expansion from the seed nodes,
optionally filtered to the relevant relations, and serialize the resulting
subgraph as a fact list. Any `Document` nodes in the subgraph contribute
their full text. The LLM gets the structured facts + supporting prose.

---

## Why the comparison is fair

- **Same LLM** (`gpt-4o-mini` by default) for both pipelines.
- **Same prompt skeleton** for the final answer step.
- **Same data** — both index every entity in the graph.
- **Bigger k** (8) for vector RAG to compensate for short node chunks.
- **One question (Q6)** is intentionally free-text summarization where
  vector RAG should be competitive or better — the comparison is honest, not
  a strawman.
- **Recall is measured**, not vibes — each question has a gold set of
  entities a correct answer must mention.

---

## Extending it

- **Real graph DB.** Swap `build_graph()` for a Neo4j connection and replace
  `expand_subgraph` with a Cypher query. The LangGraph DAG doesn't change.
- **Hybrid retrieval.** Add a node that fuses graph facts with vector-retrieved
  snippets for questions that mix relational and free-text components.
- **Noisy data.** Inject duplicates, missing edges, and contradictions into
  `mock_data.py` to see which pipeline degrades more gracefully.
- **Graph summarization.** For graphs >1k nodes, replace flat subgraph
  serialization with community-based summaries (Microsoft GraphRAG style).
