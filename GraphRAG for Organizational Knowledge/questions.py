"""
Benchmark questions + gold-standard entity sets for recall scoring.

`must_include` is the list of substrings a correct answer should mention.
We compute recall = (substrings present in the answer) / (substrings in gold).

Q1-Q5 are deliberately multi-hop relational — GraphRAG's home turf.
Q6 is intentionally free-text summarization — vector RAG's home turf.
"""

from typing import List, TypedDict


class Question(TypedDict):
    text: str
    must_include: List[str]
    why: str


QUESTIONS: List[Question] = [
    {
        "text": "Who worked on the last compliance audit and what tools did they use?",
        "must_include": ["Alice Chen", "Bob Martinez", "Frank Lee",
                         "AWS Audit Manager", "Drata", "Okta"],
        "why": "Multi-hop: Person -WORKED_ON-> Project -USED_TOOL-> Tool.",
    },
    {
        "text": "What decisions were made about our pricing model and who approved them?",
        "must_include": ["3-tier", "Eve Johnson", "Carol Wu"],
        "why": "Decision -DECISION_FOR-> Project, then Person -APPROVED-> Decision.",
    },
    {
        "text": "Which projects is Bob Martinez involved in, and what skills do his teammates bring?",
        "must_include": ["SOC2 Compliance Audit", "ML Recommendation Engine", "Zero-Trust",
                         "SOC2 Compliance", "Machine Learning", "Penetration Testing"],
        "why": "Person -WORKED_ON-> Project <-WORKED_ON- Person -HAS_SKILL-> Skill.",
    },
    {
        "text": "Who has authored documents related to the zero-trust security rollout?",
        "must_include": ["Frank Lee", "Information Security Policy"],
        "why": "Document -ABOUT-> Project, then Person -AUTHORED-> Document.",
    },
    {
        "text": "What tools are shared between the ML Recommendation Engine and the Pricing Model Redesign?",
        "must_include": ["Snowflake"],
        "why": "Set intersection across two project neighborhoods.",
    },
    {
        # Free-text summarization — should favor vector RAG.
        "text": "Summarize what the Q3 SOC2 audit report concluded about findings and remediation.",
        "must_include": ["zero critical findings", "log retention"],
        "why": "Answer is in document prose, not in graph structure.",
    },
]


def score_recall(answer: str, must_include: List[str]) -> dict:
    """Case-insensitive substring recall."""
    answer_l = answer.lower()
    hits = [s for s in must_include if s.lower() in answer_l]
    misses = [s for s in must_include if s.lower() not in answer_l]
    recall = len(hits) / len(must_include) if must_include else 0.0
    return {"recall": recall, "hits": hits, "misses": misses}
