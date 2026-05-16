"""Run the 20-query eval and report first-contact resolution.

Metrics:
  FCR (first-contact resolution): fraction of all queries the bot handled
       correctly on the first turn, where "correctly" means:
         - for answer-expected cases: bot answered (not escalated) AND
           the top retrieved doc matches the expected doc id AND
           the answer contains the must_include phrases (when specified)
         - for escalate-expected cases: bot escalated

  We also report the confusion matrix because not all errors are equal:
    - false-answer (answered when should escalate) = potential hallucination
    - false-escalate (escalated when should answer) = lost FCR but safe
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import List

from bot import build_bot
from eval_set import EVAL_CASES, EvalCase


@dataclass
class RowResult:
    case: EvalCase
    bot_decision: str
    top_doc_id: str
    top_sim: float
    answer: str
    judge_used: bool
    correct: bool
    failure_mode: str  # "" | "wrong_doc" | "missing_phrase" | "false_answer" | "false_escalate"


def grade(case: EvalCase, out: dict) -> RowResult:
    decision = out.get("decision", "unknown")
    scored = out.get("scored") or []
    top_doc_id = scored[0][0].metadata["id"] if scored else ""
    top_sim = float(out.get("top_sim", 0.0))
    answer = out.get("answer", "")
    judge_used = bool(out.get("judge_used", False))

    correct = False
    failure_mode = ""

    if case.expected == "escalate":
        if decision == "escalate":
            correct = True
        else:
            failure_mode = "false_answer"
    else:  # answer expected
        if decision == "escalate":
            failure_mode = "false_escalate"
        elif top_doc_id != case.expected_doc_id:
            failure_mode = "wrong_doc"
        else:
            missing = [p for p in case.must_include if p.lower() not in answer.lower()]
            if missing:
                failure_mode = f"missing_phrase: {missing}"
            else:
                correct = True

    return RowResult(
        case=case,
        bot_decision=decision,
        top_doc_id=top_doc_id,
        top_sim=top_sim,
        answer=answer,
        judge_used=judge_used,
        correct=correct,
        failure_mode=failure_mode,
    )


def run(verbose: bool = True) -> List[RowResult]:
    print("Building bot (this loads the embedding model on first run)...", flush=True)
    t0 = time.time()
    bot = build_bot()
    print(f"Ready in {time.time() - t0:.1f}s.\n", flush=True)

    rows: List[RowResult] = []
    for i, case in enumerate(EVAL_CASES, 1):
        out = bot.ask(case.query)
        row = grade(case, out)
        rows.append(row)
        if verbose:
            mark = "PASS" if row.correct else "FAIL"
            print(
                f"[{i:2d}] {mark}  expected={case.expected:8s} "
                f"got={row.bot_decision:8s} top={row.top_doc_id:14s} "
                f"sim={row.top_sim:.2f} judge={'Y' if row.judge_used else 'N'}"
            )
            print(f"     Q: {case.query}")
            print(f"     A: {row.answer[:160]}{'...' if len(row.answer) > 160 else ''}")
            if row.failure_mode:
                print(f"     !! {row.failure_mode}")
            print()
    return rows


def report(rows: List[RowResult]) -> None:
    n = len(rows)
    correct = sum(1 for r in rows if r.correct)
    fcr = correct / n
    answer_expected = [r for r in rows if r.case.expected == "answer"]
    escalate_expected = [r for r in rows if r.case.expected == "escalate"]
    answered_correctly = sum(1 for r in answer_expected if r.correct)
    escalated_correctly = sum(1 for r in escalate_expected if r.correct)
    false_answers = sum(1 for r in rows if r.failure_mode == "false_answer")
    false_escalates = sum(1 for r in rows if r.failure_mode == "false_escalate")
    wrong_doc = sum(1 for r in rows if r.failure_mode == "wrong_doc")
    missing_phrase = sum(1 for r in rows if r.failure_mode.startswith("missing_phrase"))

    print("=" * 68)
    print("RESULTS")
    print("=" * 68)
    print(f"First-Contact Resolution (FCR):   {correct}/{n}  = {fcr*100:.1f}%")
    print(f"  answer-expected correct:        {answered_correctly}/{len(answer_expected)}")
    print(f"  escalate-expected correct:      {escalated_correctly}/{len(escalate_expected)}")
    print()
    print("Failure breakdown:")
    print(f"  false-answer (should escalate): {false_answers}   <-- hallucination risk")
    print(f"  false-escalate (lost FCR):      {false_escalates}")
    print(f"  wrong retrieved doc:            {wrong_doc}")
    print(f"  answer missing key phrase:      {missing_phrase}")
    print("=" * 68)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    rows = run(verbose=not args.quiet)
    report(rows)
    # Exit non-zero if FCR drops below 70% (sanity gate for CI).
    fcr = sum(1 for r in rows if r.correct) / len(rows)
    return 0 if fcr >= 0.70 else 1


if __name__ == "__main__":
    sys.exit(main())
