"""Phase 3, step 1: pull PubMedQA and produce two files:

  data/pubmedqa_abstracts.jsonl  -- source abstracts, to be MERGED into the
                                     corpus (these are the "ground truth"
                                     documents the eval questions point at)
  data/eval_set.jsonl            -- N_EVAL_QUESTIONS question -> pmid pairs,
                                     the actual exam

PubMedQA's pqa_labeled rows already carry the source abstract as `CONTEXTS`
(a list of section strings) plus a `pubid` (the PMID) and a `QUESTION`. We
don't need to re-fetch anything from PubMed -- it's all in the dataset.

Usage:
    python src/build_eval_set.py
"""
import json
import random

from datasets import load_dataset

from config import EVAL_SET_PATH, N_EVAL_QUESTIONS, PUBMEDQA_ABSTRACTS_PATH

random.seed(42)  # reproducible sample -- same 50 questions every run


def main():
    print("Downloading PubMedQA (pqa_labeled split)...")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled")["train"]
    print(f"Loaded {len(ds)} rows.")

    abstracts, eval_rows = [], []
    skipped = 0

    for row in ds:
        pmid = str(row["pubid"])
        question = (row["question"] or "").strip()
        contexts = row["context"]["contexts"] if row.get("context") else None

        if not question or not contexts:
            skipped += 1
            continue

        abstract = "\n".join(c.strip() for c in contexts if c and c.strip())
        if len(abstract) < 50:  # too short to be a real abstract -- drop it
            skipped += 1
            continue

        abstracts.append({
            "pmid": pmid,
            "title": f"[PubMedQA source] {question[:80]}",
            "abstract": abstract,
            "journal": "",
            "year": "",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
        eval_rows.append({
            "question": question,
            "answer_pmid": pmid,
            "final_decision": row.get("final_decision", ""),
        })

    print(f"Usable rows: {len(abstracts)}  (skipped {skipped} with missing question/context)")

    with open(PUBMEDQA_ABSTRACTS_PATH, "w", encoding="utf-8") as f:
        for rec in abstracts:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(abstracts)} source abstracts -> {PUBMEDQA_ABSTRACTS_PATH}")

    # Sample N_EVAL_QUESTIONS for the actual exam. The rest of the abstracts
    # still get merged into the corpus as extra ground-truth documents, they
    # just aren't tested -- that's fine, more real answers in the haystack
    # only makes retrieval's job marginally easier, never impossible.
    sample = random.sample(eval_rows, min(N_EVAL_QUESTIONS, len(eval_rows)))
    with open(EVAL_SET_PATH, "w", encoding="utf-8") as f:
        for rec in sample:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sample)} eval questions -> {EVAL_SET_PATH}")
    print("\nSample question:", sample[0]["question"])
    print("Answer PMID:", sample[0]["answer_pmid"])


if __name__ == "__main__":
    main()
