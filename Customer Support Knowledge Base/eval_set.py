"""20 real-world-style support queries with expected outcomes.

Each query is labeled with:
  expected: "answer" | "escalate"
  expected_doc_id: the canonical KB entry that should ground the answer
                   (None for escalation cases)
  must_include: optional substrings that should appear in a correct answer
                (loose check; used to flag obvious hallucinations)

Mix of phrasings is intentional: some are keyword-heavy (favors BM25),
others are paraphrased (favors embeddings). The split lets us see the
value of the ensemble over either retriever alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class EvalCase:
    query: str
    expected: str  # "answer" or "escalate"
    expected_doc_id: Optional[str]
    must_include: Tuple[str, ...] = ()


EVAL_CASES: List[EvalCase] = [
    # ---- Should answer: FAQ-grounded ----
    EvalCase("How do I reset my password?", "answer", "faq-001", ("forgot password",)),
    EvalCase("I forgot my login and can't get into my account", "answer", "faq-001"),
    EvalCase("What's the storage limit on the Plus plan?", "answer", "faq-002", ("2 TB",)),
    EvalCase("How much does the Business plan cost per user?", "answer", "faq-002", ("24.99",)),
    EvalCase("How do I enable two-factor authentication?", "answer", "faq-003", ("Security",)),
    EvalCase("Can I share files with people who aren't on CloudSync?", "answer", "faq-004", ("link",)),
    EvalCase("How do I cancel my subscription?", "answer", "faq-005", ("Billing",)),
    EvalCase("Is there an iPhone app?", "answer", "faq-007", ("iOS",)),
    EvalCase("How long are deleted files kept on the Free plan?", "answer", "faq-008", ("30 days",)),
    EvalCase("Is my data encrypted at rest?", "answer", "faq-009", ("AES-256",)),
    EvalCase("Do you have a discount for nonprofits?", "answer", "faq-010", ("nonprofit",)),
    # ---- Should answer: ticket-grounded (paraphrased) ----
    EvalCase("My CloudSync is stuck on 'Preparing to upload' on Windows", "answer", "ticket-1042", ("cache",)),
    EvalCase("Why can't I upload a 10 GB file from the website?", "answer", "ticket-1108", ("5 GB",)),
    EvalCase("I got a new phone and my 2FA codes don't work anymore", "answer", "ticket-1175", ("backup",)),
    EvalCase("The desktop app crashes on launch after I updated to macOS Sonoma", "answer", "ticket-1356", ("5.0.2",)),
    EvalCase("Where can I request a GDPR data export?", "answer", "ticket-1521", ("Privacy",)),
    # ---- Should answer: manual-grounded ----
    EvalCase("Can I install CloudSync on Ubuntu?", "answer", "manual-install", ("Ubuntu",)),
    EvalCase("What are the API rate limits?", "answer", "manual-api", ("600",)),
    # ---- Should escalate: out-of-scope / not in KB ----
    EvalCase("Can CloudSync integrate with Salesforce?", "escalate", None),
    EvalCase("Is there a dark mode in the desktop app?", "escalate", None),
]


def summary() -> None:
    n_ans = sum(1 for c in EVAL_CASES if c.expected == "answer")
    n_esc = sum(1 for c in EVAL_CASES if c.expected == "escalate")
    print(f"{len(EVAL_CASES)} cases: {n_ans} answer-expected, {n_esc} escalate-expected")


if __name__ == "__main__":
    summary()
