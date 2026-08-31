"""Ingest PubMedQA dataset, merge source abstracts into data/abstracts.jsonl, and construct data/eval_set.json.

Usage:
    python src/ingest_pubmedqa.py
"""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import requests

from config import ABSTRACTS_PATH, DATA_DIR

PUBMEDQA_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
EVAL_SET_PATH = DATA_DIR / "eval_set.json"


def fetch_pubmedqa_raw():
    print(f"Downloading PubMedQA from {PUBMEDQA_URL}...")
    r = requests.get(PUBMEDQA_URL, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_titles_and_journals(pmids, batch_size=200):
    """Fetch official article titles and journals via PubMed E-Utilities in batches."""
    metadata = {}
    print(f"Fetching titles/metadata for {len(pmids)} PMIDs via NCBI E-Utilities...")
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={','.join(batch)}&retmode=xml"
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                for article in root.findall(".//PubmedArticle"):
                    pmid = article.findtext(".//MedlineCitation/PMID")
                    title = article.findtext(".//Article/ArticleTitle") or ""
                    journal = article.findtext(".//Article/Journal/Title") or "PubMed"
                    if pmid:
                        metadata[pmid] = {"title": title.strip(), "journal": journal.strip()}
        except Exception as e:
            print(f"Warning: batch efetch failed for index {i}: {e}")
        time.sleep(0.3)
    print(f"Fetched metadata for {len(metadata)} articles.")
    return metadata


def main():
    pqal_data = fetch_pubmedqa_raw()
    pmids = list(pqal_data.keys())
    print(f"Loaded {len(pqal_data)} PubMedQA records.")

    ncbi_meta = fetch_titles_and_journals(pmids)

    # Load existing abstracts to avoid duplicate PMIDs
    existing_records = []
    existing_pmids = set()
    if ABSTRACTS_PATH.exists():
        with open(ABSTRACTS_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_records.append(rec)
                    existing_pmids.add(str(rec["pmid"]))

    print(f"Existing corpus size: {len(existing_records)} abstracts.")

    added_count = 0
    pubmedqa_abstract_records = []
    eval_items = []

    for idx, (pmid, item) in enumerate(pqal_data.items()):
        meta = ncbi_meta.get(pmid, {})
        title = meta.get("title") or item.get("QUESTION") or f"PubMed Abstract {pmid}"
        journal = meta.get("journal") or "PubMed"
        abstract_text = "\n\n".join(item.get("CONTEXTS", [])).strip()
        year = str(item.get("YEAR", "2020"))
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

        rec = {
            "pmid": str(pmid),
            "title": title,
            "abstract": abstract_text,
            "journal": journal,
            "year": year,
            "url": url,
        }
        pubmedqa_abstract_records.append(rec)

        if str(pmid) not in existing_pmids:
            existing_records.append(rec)
            existing_pmids.add(str(pmid))
            added_count += 1

        # Construct evaluation set items (take first 50 items for standard benchmark)
        if len(eval_items) < 50:
            eval_items.append({
                "id": f"eval_{len(eval_items) + 1}",
                "question": item.get("QUESTION"),
                "pmid": str(pmid),
                "final_decision": item.get("final_decision"),
                "long_answer": item.get("LONG_ANSWER"),
                "contexts": item.get("CONTEXTS", []),
            })

    # Save updated abstracts.jsonl
    print(f"Adding {added_count} new PubMedQA abstracts to corpus.")
    with open(ABSTRACTS_PATH, "w", encoding="utf-8") as f:
        for rec in existing_records:
            f.write(json.dumps(rec) + "\n")

    print(f"Updated {ABSTRACTS_PATH} - total corpus size: {len(existing_records)} abstracts.")

    # Save data/eval_set.json
    with open(EVAL_SET_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_items, f, indent=2)

    print(f"Saved {len(eval_items)} evaluation questions to {EVAL_SET_PATH}")


if __name__ == "__main__":
    main()
