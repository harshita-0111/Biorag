"""Step 4: Evaluate retrieval quality against the PubMedQA evaluation set.

Calculates Hit@1, Hit@3, Hit@5, Hit@10, and Mean Reciprocal Rank (MRR).

Usage:
    python src/eval.py
"""
import json
import sys
from pathlib import Path

# Ensure src directory is in sys.path
src_dir = Path(__file__).resolve().parent
root_dir = src_dir.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from config import DATA_DIR
from search import search

EVAL_SET_PATH = DATA_DIR / "eval_set.json"
RESULTS_PATH = DATA_DIR / "eval_results_baseline.json"


def evaluate_retrieval(eval_items, k_max=10):
    """Run retrieval evaluation for each query and compute Hit@K and MRR metrics."""
    results = []
    hit_1_count = 0
    hit_3_count = 0
    hit_5_count = 0
    hit_10_count = 0
    mrr_sum = 0.0

    total = len(eval_items)

    for item in eval_items:
        query = item["question"]
        target_pmid = str(item["pmid"])

        hits = search(query, k=k_max)

        # Determine rank of target_pmid in retrieved results
        rank = None
        for i, hit in enumerate(hits, 1):
            retrieved_pmid = str(hit.get("meta", {}).get("pmid", ""))
            if retrieved_pmid == target_pmid:
                rank = i
                break

        hit_1 = 1 if (rank is not None and rank <= 1) else 0
        hit_3 = 1 if (rank is not None and rank <= 3) else 0
        hit_5 = 1 if (rank is not None and rank <= 5) else 0
        hit_10 = 1 if (rank is not None and rank <= 10) else 0
        rr = (1.0 / rank) if rank is not None else 0.0

        hit_1_count += hit_1
        hit_3_count += hit_3
        hit_5_count += hit_5
        hit_10_count += hit_10
        mrr_sum += rr

        results.append({
            "id": item["id"],
            "question": query,
            "target_pmid": target_pmid,
            "rank": rank,
            "hit_at_1": bool(hit_1),
            "hit_at_3": bool(hit_3),
            "hit_at_5": bool(hit_5),
            "hit_at_10": bool(hit_10),
            "reciprocal_rank": round(rr, 4),
            "top_retrieved_pmids": [str(h.get("meta", {}).get("pmid", "")) for h in hits[:5]],
        })

    metrics = {
        "total_questions": total,
        "hit_at_1": round(hit_1_count / total, 4),
        "hit_at_3": round(hit_3_count / total, 4),
        "hit_at_5": round(hit_5_count / total, 4),
        "hit_at_10": round(hit_10_count / total, 4),
        "mrr": round(mrr_sum / total, 4),
    }

    return metrics, results


def main():
    if not EVAL_SET_PATH.exists():
        print(f"Error: {EVAL_SET_PATH} not found. Run python src/ingest_pubmedqa.py first.")
        sys.exit(1)

    with open(EVAL_SET_PATH, encoding="utf-8") as f:
        eval_items = json.load(f)

    print(f"Loaded {len(eval_items)} evaluation questions from {EVAL_SET_PATH}.")
    print("Running baseline retrieval evaluation...\n")

    metrics, detailed_results = evaluate_retrieval(eval_items)

    output_data = {
        "metrics": metrics,
        "details": detailed_results,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print("=" * 60)
    print("           BASELINE RETRIEVAL EVALUATION METRICS           ")
    print("=" * 60)
    print(f"Total Questions Evaluated : {metrics['total_questions']}")
    print(f"Hit@1  (Rank 1 match)     : {metrics['hit_at_1'] * 100:.1f}%")
    print(f"Hit@3  (Top 3 match)      : {metrics['hit_at_3'] * 100:.1f}%")
    print(f"Hit@5  (Top 5 match)      : {metrics['hit_at_5'] * 100:.1f}%")
    print(f"Hit@10 (Top 10 match)     : {metrics['hit_at_10'] * 100:.1f}%")
    print(f"MRR (Mean Reciprocal Rank): {metrics['mrr']:.4f}")
    print("=" * 60)
    print(f"\nBaseline results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
