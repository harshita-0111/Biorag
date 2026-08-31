# BioRAG — Agentic RAG over PubMed with a self-evaluating CI gate

A retrieval-augmented question answering service over biomedical literature.
Answers are grounded in PubMed abstracts and cite their sources. Retrieval
quality is measured against a labelled eval set, and CI blocks deploys on
regression.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional — raises the NCBI rate limit from 3/s to 10/s. Create a `.env`:

```
NCBI_API_KEY=your_key_here
NCBI_EMAIL=you@example.com
```

Free key: https://account.ncbi.nlm.nih.gov/settings/

## Phase 1 — run it

```bash
cd biorag
python src/fetch_pubmed.py      # ~3-6 min  -> data/abstracts.jsonl
python src/index.py             # ~5-15 min -> data/chroma/
python src/search.py "does metformin reduce cardiovascular risk"
```

If the last command returns relevant abstracts, Phase 1 is done.

## Roadmap

| Phase | Deliverable | Est. hours |
|---|---|---|
| 1 | Ingest, chunk, embed, retrieve | 5 |
| 2 | FastAPI service: `/query`, `/health` | 4 |
| 3 | Eval set + baseline retrieval metrics | 4 |
| 4 | LangGraph agent loop, re-measure | 6 |
| 5 | Answer generation with citations + refusal | 4 |
| 6 | Docker + cloud deploy | 4 |
| 7 | GitHub Actions running eval on every push | 2 |
| 8 | Minimal frontend | 3 |

## Datasets

- **PubMed E-utilities** (used here) — https://www.ncbi.nlm.nih.gov/books/NBK25501/
- **PubMedQA** — 1k expert-labelled QA pairs with contexts, ideal as a
  ready-made eval set: https://huggingface.co/datasets/qiaojin/PubMedQA
- **MedRAG/pubmed** — 23M pre-chunked PubMed snippets if you want scale
  without writing an ingester: https://huggingface.co/datasets/MedRAG/pubmed
- **BioASQ** — biomedical QA benchmark, requires free registration:
  http://bioasq.org/

## Design decisions worth defending in an interview

- **Domain-specific embeddings.** `NeuML/pubmedbert-base-embeddings` is trained
  on PubMed text, so it separates biomedical concepts a generic model conflates.
- **Title prepended to every chunk.** A chunk from the middle of an abstract
  loses its subject otherwise; this restores standalone context.
- **Sentence-boundary chunking with overlap.** Avoids severing a finding from
  its effect size across a chunk break.
- **Cosine similarity on normalised vectors.** Magnitude carries no meaning
  for sentence embeddings.
