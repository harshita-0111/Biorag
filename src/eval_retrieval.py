"""Phase 3, step 3: run the eval set against retrieval and compute hit rate.

For each question, checks whether the labelled correct PMID appears anywhere
in the top-K retrieved chunks (deduped by PMID, since one abstract can supply
multiple chunks). That's "hit rate" -- the single number this whole phase
exists to produce.

Usage:
    python src/eval_retrieval.py                  # naive retrieval (baseline)
    python src/eval_retrieval.py --tag baseline    # explicit output tag
"""
import argparse
import json
import time

from config import DATA_DIR, EVAL_SET_PATH, TOP_K
from search import search


def load_eval_set():
    with open(EVAL_SET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def retrieved_pmids(question, k=TOP_K):
    """Naive retrieval: embed the question as-is, return top-k unique PMIDs
    in rank order. This is the Phase 3 baseline -- one embedding lookup,
    nothing smarter."""
    hits = search(question, k=k * 2)  # over-fetch a bit before deduping
    seen, out = set(), []
    for h in hits:
        pmid = h["meta"]["pmid"]
        if pmid in seen:
            continue
        seen.add(pmid)
        out.append(pmid)
        if len(out) >= k:
            break
    return out


def run_eval(retrieve_fn, label="run"):
    """retrieve_fn(question) -> list[pmid], ranked. Swap this function to
    evaluate a different retrieval strategy (e.g. the Phase 4 agent) without
    touching the scoring logic below."""
    rows = load_eval_set()
    results, hits = [], 0

    t0 = time.time()
    for i, row in enumerate(rows, 1):
        q, answer = row["question"], row["answer_pmid"]
        got = retrieve_fn(q)
        hit = answer in got
        hits += hit
        results.append({
            "question": q,
            "answer_pmid": answer,
            "retrieved_pmids": got,
            "hit": hit,
        })
        print(f"[{i:2d}/{len(rows)}] {'HIT ' if hit else 'MISS'}  {q[:70]}")

    elapsed = time.time() - t0
    hit_rate = hits / len(rows) if rows else 0.0

    summary = {
        "label": label,
        "n_questions": len(rows),
        "hits": hits,
        "hit_rate": round(hit_rate, 4),
        "elapsed_sec": round(elapsed, 1),
        "results": results,
    }

    out_path = DATA_DIR / f"eval_results_{label}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"{label}: {hits}/{len(rows)} = {hit_rate:.1%} hit rate  ({elapsed:.1f}s)")
    print(f"Saved -> {out_path}")

    misses = [r for r in results if not r["hit"]]
    if misses:
        print(f"\n{len(misses)} misses (these are Phase 4's target list):")
        for m in misses[:10]:
            print(f"  - {m['question'][:80]}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args()
    run_eval(retrieved_pmids, label=args.tag)
