"""Phase 3, step 2: merge the topic-search corpus with the PubMedQA source
abstracts into one file, so both get indexed together. This is what makes
the eval set's ground-truth documents sit inside a pile of topical
distractors instead of being the only thing in the corpus.

Usage:
    python src/merge_corpus.py
"""
import json

from config import ABSTRACTS_PATH, MERGED_ABSTRACTS_PATH, PUBMEDQA_ABSTRACTS_PATH


def load(path):
    if not path.exists():
        print(f"  missing: {path} -- run the script that produces it first")
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    topic = load(ABSTRACTS_PATH)
    qa = load(PUBMEDQA_ABSTRACTS_PATH)
    print(f"Topic-search abstracts: {len(topic)}")
    print(f"PubMedQA source abstracts: {len(qa)}")

    seen, merged = set(), []
    # PubMedQA sources first so if a PMID exists in both, we keep the version
    # with the guaranteed-clean ground-truth abstract text.
    for rec in qa + topic:
        if rec["pmid"] in seen:
            continue
        seen.add(rec["pmid"])
        merged.append(rec)

    with open(MERGED_ABSTRACTS_PATH, "w", encoding="utf-8") as f:
        for rec in merged:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dupes = (len(topic) + len(qa)) - len(merged)
    print(f"Merged corpus: {len(merged)} unique abstracts ({dupes} duplicate PMIDs dropped)")
    print(f"-> {MERGED_ABSTRACTS_PATH}")
    print("\nNext: re-run indexing against this merged file (see index.py CORPUS note).")


if __name__ == "__main__":
    main()
