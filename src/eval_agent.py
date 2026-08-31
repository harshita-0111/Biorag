"""Phase 4, final step: rerun the exact same eval set through the agent and
compare against the Phase 3 baseline. This produces the headline number.

Usage:
    python src/eval_agent.py
"""
import json

from agent import agent_retrieve
from config import DATA_DIR
from eval_retrieval import run_eval


def main():
    agent_summary = run_eval(agent_retrieve, label="agent")

    baseline_path = DATA_DIR / "eval_results_baseline.json"
    if not baseline_path.exists():
        print("\nNo baseline found -- run `python src/eval_retrieval.py` first "
              "to get the naive-retrieval number to compare against.")
        return

    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)

    b_rate, a_rate = baseline["hit_rate"], agent_summary["hit_rate"]
    delta = a_rate - b_rate

    print("\n" + "=" * 60)
    print("PHASE 3 vs PHASE 4")
    print(f"  Naive retrieval (baseline): {b_rate:.1%}  ({baseline['hits']}/{baseline['n_questions']})")
    print(f"  Agentic retrieval:          {a_rate:.1%}  ({agent_summary['hits']}/{agent_summary['n_questions']})")
    print(f"  Delta:                      {delta:+.1%}")

    # which specific questions flipped from miss to hit -- the concrete
    # examples worth having ready for an interview
    b_by_q = {r["question"]: r["hit"] for r in baseline["results"]}
    flipped = [r["question"] for r in agent_summary["results"]
               if r["hit"] and not b_by_q.get(r["question"], False)]
    if flipped:
        print(f"\n{len(flipped)} questions the agent fixed that naive retrieval missed:")
        for q in flipped[:5]:
            print(f"  - {q[:90]}")


if __name__ == "__main__":
    main()
