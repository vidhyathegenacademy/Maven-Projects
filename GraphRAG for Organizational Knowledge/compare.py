"""
CLI: run both pipelines on the benchmark questions and print a recall summary.

For richer interactive exploration, run `streamlit run ui.py` instead.
"""

from __future__ import annotations

import textwrap

from tabulate import tabulate

from vector_rag import VectorRAG
from graph_rag import GraphRAG
from questions import QUESTIONS, score_recall


def _wrap(s: str, width: int = 90) -> str:
    return "\n".join(textwrap.fill(line, width=width) for line in s.splitlines())


def run() -> None:
    print("Initializing pipelines...")
    vector = VectorRAG(k=8)
    graph = GraphRAG(hops=2)

    summary_rows = []

    for i, q in enumerate(QUESTIONS, 1):
        print("\n" + "=" * 100)
        print(f"Q{i}: {q['text']}")
        print(f"     ({q['why']})")
        print("=" * 100)

        v_out = vector.answer(q["text"])
        g_out = graph.answer(q["text"])

        v_score = score_recall(v_out["answer"], q["must_include"])
        g_score = score_recall(g_out["answer"], q["must_include"])

        print(f"\nGold entities ({len(q['must_include'])}): {', '.join(q['must_include'])}")
        print(f"\nVector RAG  recall = {v_score['recall']:.0%}  "
              f"hits={v_score['hits']}  misses={v_score['misses']}")
        print(f"GraphRAG    recall = {g_score['recall']:.0%}  "
              f"hits={g_score['hits']}  misses={g_score['misses']}")
        print(f"GraphRAG    linker={g_out['linker_used']}  "
              f"seeds={g_out['seed_ids']}  relations={g_out['relations']}")

        print("\n--- Vector RAG answer ---")
        print(_wrap(v_out["answer"]))
        print("\n--- GraphRAG answer ---")
        print(_wrap(g_out["answer"]))

        summary_rows.append([
            f"Q{i}",
            f"{v_score['recall']:.0%}",
            f"{g_score['recall']:.0%}",
        ])

    print("\n" + "=" * 100)
    print("RECALL SUMMARY")
    print("=" * 100)
    print(tabulate(summary_rows, headers=["Question", "Vector RAG", "GraphRAG"], tablefmt="github"))


if __name__ == "__main__":
    run()
