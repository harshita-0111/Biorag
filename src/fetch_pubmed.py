"""Step 1: pull abstracts from PubMed via NCBI E-utilities into data/abstracts.jsonl

Usage:
    python src/fetch_pubmed.py

No auth required. An NCBI API key is optional and just raises the rate limit.
"""
import json
import time
import xml.etree.ElementTree as ET

import requests
from tqdm import tqdm

from config import (
    ABSTRACTS_PATH,
    EFETCH_BATCH,
    NCBI_API_KEY,
    NCBI_EMAIL,
    NCBI_TOOL,
    SEARCH_QUERY,
    TARGET_DOCS,
)

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SLEEP = 0.11 if NCBI_API_KEY else 0.35  # stay under 10/s or 3/s respectively


def _params(**extra):
    p = {"db": "pubmed", "tool": NCBI_TOOL, "email": NCBI_EMAIL}
    if NCBI_API_KEY:
        p["api_key"] = NCBI_API_KEY
    p.update(extra)
    return p


def esearch(query, retmax):
    """Return a list of PMIDs matching the query."""
    r = requests.get(
        f"{BASE}/esearch.fcgi",
        params=_params(term=query, retmax=retmax, retmode="json", sort="relevance"),
        timeout=30,
    )
    r.raise_for_status()
    result = r.json()["esearchresult"]
    print(f"PubMed reports {result['count']} total matches; taking {retmax}.")
    return result["idlist"]


def efetch(pmids):
    """Fetch full records for a batch of PMIDs as XML."""
    r = requests.post(
        f"{BASE}/efetch.fcgi",
        data=_params(id=",".join(pmids), retmode="xml"),
        timeout=60,
    )
    r.raise_for_status()
    return r.text


def parse_articles(xml_text):
    """Extract pmid, title, abstract, journal, year from a PubmedArticleSet."""
    root = ET.fromstring(xml_text)
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid_el = art.find(".//PMID")
        if pmid_el is None:
            continue
        pmid = pmid_el.text

        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""

        # Abstracts are often split into labelled sections (BACKGROUND, METHODS...)
        parts = []
        for seg in art.findall(".//Abstract/AbstractText"):
            label = seg.get("Label")
            text = "".join(seg.itertext()).strip()
            if not text:
                continue
            parts.append(f"{label}: {text}" if label else text)
        abstract = "\n".join(parts).strip()
        if not abstract:
            continue  # skip records with no abstract -- useless for RAG

        journal_el = art.find(".//Journal/Title")
        year_el = art.find(".//JournalIssue/PubDate/Year")

        out.append({
            "pmid": pmid,
            "title": title.strip(),
            "abstract": abstract,
            "journal": journal_el.text if journal_el is not None else "",
            "year": year_el.text if year_el is not None else "",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return out


def main():
    pmids = esearch(SEARCH_QUERY, TARGET_DOCS)
    print(f"Got {len(pmids)} PMIDs. Fetching records...")

    records, skipped = [], 0
    batches = [pmids[i:i + EFETCH_BATCH] for i in range(0, len(pmids), EFETCH_BATCH)]

    for batch in tqdm(batches, desc="efetch"):
        for attempt in range(3):
            try:
                records.extend(parse_articles(efetch(batch)))
                break
            except Exception as e:
                if attempt == 2:
                    skipped += len(batch)
                    print(f"\n  batch failed after 3 tries: {e}")
                else:
                    time.sleep(2 ** attempt)
        time.sleep(SLEEP)

    with open(ABSTRACTS_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(records)} abstracts to {ABSTRACTS_PATH}")
    if skipped:
        print(f"Skipped {skipped} PMIDs due to fetch errors.")
    if records:
        avg = sum(len(r["abstract"]) for r in records) / len(records)
        print(f"Mean abstract length: {avg:.0f} chars")


if __name__ == "__main__":
    main()
