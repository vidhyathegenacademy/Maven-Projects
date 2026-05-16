"""
Baseline vector RAG over the same organizational knowledge.

Every node (person, project, skill, tool, document, decision) is flattened
into a short text chunk, embedded with OpenAI embeddings, indexed in FAISS,
and retrieved top-k by cosine similarity. The LLM then answers from the
retrieved chunks. This is the apples-to-apples baseline for graph_rag.py.

Note: k defaults to 8 (not 5) so vector RAG has a fair shot at the kind of
"enumerate everything related to X" questions that motivate GraphRAG. Even
with k=8, top-k can miss entities that semantically resemble none of the
query tokens — which is exactly the failure mode the comparison exposes.
"""

from __future__ import annotations

from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from data.mock_data import (
    PEOPLE, PROJECTS, SKILLS, TOOLS, DOCUMENTS, DECISIONS,
)
from llm import get_llm, get_embeddings


def _node_chunks() -> List[Document]:
    """Flatten every graph node into a single text chunk for indexing."""
    docs: List[Document] = []

    for p in PEOPLE:
        docs.append(Document(
            page_content=f"Person: {p['name']}. Role: {p['role']}. Team: {p['team']}.",
            metadata={"id": p["id"], "kind": "Person"},
        ))

    for proj in PROJECTS:
        docs.append(Document(
            page_content=(
                f"Project: {proj['name']}. Status: {proj['status']}. "
                f"Started: {proj['started']}. Ended: {proj.get('ended') or 'ongoing'}. "
                f"Summary: {proj['summary']}"
            ),
            metadata={"id": proj["id"], "kind": "Project"},
        ))

    for s in SKILLS:
        docs.append(Document(
            page_content=f"Skill: {s['name']} (category: {s['category']}).",
            metadata={"id": s["id"], "kind": "Skill"},
        ))

    for t in TOOLS:
        docs.append(Document(
            page_content=f"Tool: {t['name']} (vendor: {t['vendor']}).",
            metadata={"id": t["id"], "kind": "Tool"},
        ))

    for d in DOCUMENTS:
        docs.append(Document(
            page_content=f"Document: {d['title']} (type: {d['type']}). Content: {d['content']}",
            metadata={"id": d["id"], "kind": "Document"},
        ))

    for d in DECISIONS:
        docs.append(Document(
            page_content=f"Decision: {d['title']} (date: {d['date']}). Rationale: {d['rationale']}",
            metadata={"id": d["id"], "kind": "Decision"},
        ))

    return docs


_PROMPT = ChatPromptTemplate.from_template(
    "You are an assistant answering questions about an organization using only "
    "the retrieved context below. Be precise — name every person, project, "
    "tool, and decision the question asks about. If the context is "
    "insufficient, say so explicitly rather than guessing.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


class VectorRAG:
    def __init__(self, k: int = 8):
        self.k = k
        self.store = FAISS.from_documents(_node_chunks(), get_embeddings())
        self.llm = get_llm()

    def retrieve(self, query: str) -> List[Document]:
        return self.store.similarity_search(query, k=self.k)

    def answer(self, query: str) -> dict:
        docs = self.retrieve(query)
        context = "\n".join(f"- {d.page_content}" for d in docs)
        resp = self.llm.invoke(_PROMPT.format(context=context, question=query))
        return {
            "answer": resp.content,
            "retrieved": [d.page_content for d in docs],
            "retrieved_ids": [d.metadata.get("id") for d in docs],
        }


if __name__ == "__main__":
    rag = VectorRAG()
    out = rag.answer("Who worked on the last compliance audit and what tools did they use?")
    print("=== Retrieved ===")
    for r in out["retrieved"]:
        print("-", r)
    print("\n=== Answer ===")
    print(out["answer"])
