"""
GraphRAG pipeline as a LangGraph state machine.

  link_entities ──► (seeds empty?) ──► heuristic_fallback ──┐
        │                                                   │
        └──────────────────────────────────────────────────► expand_subgraph
                                                                    │
                                                                    ▼
                                                            attach_documents
                                                                    │
                                                                    ▼
                                                                generate

The conditional fallback edge is the reason this is a LangGraph DAG instead of
a plain function chain: when the LLM linker returns nothing useful, we route
to the regex/topic-map linker before giving up.
"""

from __future__ import annotations

from typing import List, TypedDict, Optional

import networkx as nx
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from graph_builder import (
    build_graph,
    llm_link_entities,
    heuristic_link_entities,
    expand_subgraph,
    serialize_subgraph,
)
from data.mock_data import DOCUMENTS
from llm import get_llm


class GraphRAGState(TypedDict, total=False):
    query: str
    seed_ids: List[str]
    relations: Optional[List[str]]
    subgraph: nx.MultiDiGraph
    subgraph_text: str
    document_snippets: List[str]
    answer: str
    linker_used: str  # "llm" or "heuristic"


# ----- Nodes -----

def _node_llm_link(graph, llm):
    def _run(state: GraphRAGState) -> GraphRAGState:
        seeds, relations = llm_link_entities(graph, state["query"], llm)
        return {"seed_ids": seeds, "relations": relations or None, "linker_used": "llm"}
    return _run


def _node_heuristic_fallback(graph):
    def _run(state: GraphRAGState) -> GraphRAGState:
        seeds = heuristic_link_entities(graph, state["query"])
        return {"seed_ids": seeds, "linker_used": "heuristic"}
    return _run


def _node_expand(graph, hops: int):
    def _run(state: GraphRAGState) -> GraphRAGState:
        seeds = state.get("seed_ids") or []
        if not seeds:
            return {"subgraph": nx.MultiDiGraph(), "subgraph_text": "(no entities linked)"}
        sub = expand_subgraph(graph, seeds, hops=hops, relation_filter=state.get("relations"))
        # Drop the relation filter if it produced an empty graph — better some
        # neighborhood than none.
        if sub.number_of_edges() == 0 and state.get("relations"):
            sub = expand_subgraph(graph, seeds, hops=hops, relation_filter=None)
        return {"subgraph": sub, "subgraph_text": serialize_subgraph(sub)}
    return _run


def _node_attach_docs():
    docs_by_id = {d["id"]: d for d in DOCUMENTS}

    def _run(state: GraphRAGState) -> GraphRAGState:
        snippets: List[str] = []
        sub = state.get("subgraph")
        if sub is not None:
            for nid, attrs in sub.nodes(data=True):
                if attrs.get("kind") == "Document" and nid in docs_by_id:
                    d = docs_by_id[nid]
                    snippets.append(f"{d['title']}: {d['content']}")
        return {"document_snippets": snippets}
    return _run


_PROMPT = ChatPromptTemplate.from_template(
    "You are an assistant answering questions about an organization. Treat the "
    "structured graph facts as the primary source of truth and use document "
    "snippets only for supporting prose detail. Be precise — name every person, "
    "project, tool, and decision the question asks about. If the context is "
    "insufficient, say so explicitly rather than guessing.\n\n"
    "=== Graph Facts ===\n{graph_facts}\n\n"
    "=== Document Snippets ===\n{doc_snippets}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


def _node_generate(llm):
    def _run(state: GraphRAGState) -> GraphRAGState:
        prompt = _PROMPT.format(
            graph_facts=state.get("subgraph_text", "(empty)"),
            doc_snippets="\n".join(f"- {s}" for s in state.get("document_snippets", [])) or "(none)",
            question=state["query"],
        )
        resp = llm.invoke(prompt)
        return {"answer": resp.content}
    return _run


# ----- Conditional routing -----

def _route_after_llm_link(state: GraphRAGState) -> str:
    """If the LLM linker produced nothing, fall back to the heuristic linker."""
    return "expand" if state.get("seed_ids") else "fallback"


# ----- Public class -----

class GraphRAG:
    def __init__(self, hops: int = 2):
        self.graph = build_graph()
        self.llm = get_llm()
        self.app = self._build(hops)

    def _build(self, hops: int):
        sg = StateGraph(GraphRAGState)
        sg.add_node("link",     _node_llm_link(self.graph, self.llm))
        sg.add_node("fallback", _node_heuristic_fallback(self.graph))
        sg.add_node("expand",   _node_expand(self.graph, hops=hops))
        sg.add_node("docs",     _node_attach_docs())
        sg.add_node("generate", _node_generate(self.llm))

        sg.set_entry_point("link")
        sg.add_conditional_edges("link", _route_after_llm_link,
                                 {"expand": "expand", "fallback": "fallback"})
        sg.add_edge("fallback", "expand")
        sg.add_edge("expand", "docs")
        sg.add_edge("docs", "generate")
        sg.add_edge("generate", END)
        return sg.compile()

    def answer(self, query: str) -> dict:
        final = self.app.invoke({"query": query})
        return {
            "answer": final.get("answer", ""),
            "seed_ids": final.get("seed_ids", []),
            "relations": final.get("relations"),
            "linker_used": final.get("linker_used", "unknown"),
            "subgraph": final.get("subgraph"),
            "graph_facts": final.get("subgraph_text", ""),
            "document_snippets": final.get("document_snippets", []),
        }


if __name__ == "__main__":
    rag = GraphRAG()
    out = rag.answer("Who worked on the last compliance audit and what tools did they use?")
    print("Linker:", out["linker_used"])
    print("Seeds:", out["seed_ids"])
    print("Relations:", out["relations"])
    print("\n=== Graph Facts ===\n", out["graph_facts"])
    print("\n=== Answer ===\n", out["answer"])
