# BioRAG: Agentic RAG System over PubMed

BioRAG is an agentic, retrieval-augmented question-answering system designed to query biomedical literature. It features a LangGraph-driven search and validation loop that rewrites queries, grades relevance, and retries retrieval, generating grounded answers with inline citations and explicit refusal paths.

---

## System Architecture

The following diagram illustrates the agentic workflow powered by **LangGraph**:

```mermaid
graph TD
    UserQuery([User Question]) --> Rewrite[Node: Rewrite Query]
    Rewrite --> Retrieve[Node: Vector Retrieve]
    Retrieve --> Grade[Node: Grade Relevance]
    Grade --> Decide{Decide: Enough Evidence?}
    
    Decide -- "No (Attempts < Max)" --> Rewrite
    Decide -- "Yes / Max Attempts" --> Generate[Generate Cited Answer]
    
    Generate --> Output([Cited Answer / Refusal])

    subgraph "Vector Database"
        Retrieve -.-> ChromaDB[(ChromaDB)]
    end

    subgraph "LLM (Groq / Compound)"
        Rewrite -.-> LLM_Node[LLM]
        Grade -.-> LLM_Node
        Generate -.-> LLM_Node
    end
```

---

## Core Features

1. **LangGraph Agent Loop**: Outperforms naive retrieval by executing an iterative loop:
   * **Query Rewrite**: Rephrase the query using alternate clinical terminology.
   * **Relevance Grading**: Evaluates each retrieved chunk using LLM-as-a-judge to filter out noise.
   * **Conditional Retry**: Loops back to rewrite and search again if evidence is weak.
2. **Domain-Tuned Embeddings**: Uses `NeuML/pubmedbert-base-embeddings` (pretrained on PubMed corpus) to capture fine-grained medical semantics.
3. **Grounded Answers with Citations**: LLM is constrained to use only retrieved abstracts, citing sources as `[PMID:XXXXX]`. Claims are cross-checked programmatically.
4. **Explicit Refusal Path**: Instead of hallucinating, the system refuses to answer (`"I don't have enough relevant literature..."`) if no relevant chunks pass the grader.
5. **FastAPI Web Service**: Serves health checks, vector similarity queries, and full agentic QA endpoints.
6. **Robust Error & Rate-Limit Resilience**: Embedded exponential backoff retry loops mitigate API rate limits (HTTP 429) during batch grading.

---

## Getting Started

### 1. Installation
Clone the repository, create a virtual environment, and install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the project root:
```env
# Required for agentic loop and answering (Phase 4 & 5)
GROQ_API_KEY=your_groq_api_key_here

# Optional: Raises NCBI rate limits from 3/s to 10/s (Phase 1)
NCBI_API_KEY=your_ncbi_api_key_here
NCBI_EMAIL=your.email@example.com
```
*Note: `.env` is ignored by Git in `.gitignore`.*

---

## How to Run

### Phase 3: Build Eval Set, Merge & Index Corpus
```bash
# 1. Download PubMedQA dataset and construct the evaluation set
python src/build_eval_set.py

# 2. Merge target abstracts with the topic-search corpus
python src/merge_corpus.py

# 3. Chunk, embed, and index the merged corpus into ChromaDB
python src/index.py

# 4. Measure the baseline naive retrieval hit rate
python src/eval_retrieval.py
```

### Phase 4: Run Agentic Evaluation Benchmark
```bash
# Rerun the evaluation set through the agentic loop and measure improvement
python src/eval_agent.py
```

### Phase 5: Run Grounded Question-Answering CLI
```bash
# Query the full agentic QA pipeline (returns cited answer or refusal)
python src/answer.py "Are complex coronary lesions more frequent in patients with diabetes mellitus?"
```

---

## FastAPI Web API

To start the FastAPI server locally:
```bash
uvicorn src.api:app --reload --port 8000
```

### Exposed Endpoints

*   **`GET /health`**: Returns system health status, total number of indexed chunks, and active embedding model name.
*   **`POST /query`**: Performs naive similarity search over PubMed abstracts.
    ```json
    {
      "query": "insulin resistance",
      "k": 3
    }
    ```
*   **`POST /answer`**: Runs the full LangGraph agentic loop to return a cited answer or a clean refusal.
    ```json
    {
      "query": "Are complex coronary lesions more frequent in patients with diabetes mellitus?"
    }
    ```

---

## Evaluation Results (PubMedQA Benchmark)

Evaluated against a **50-question hand-labeled test set**:

| Strategy | Hit Rate @ K=5 | Description |
|---|---|---|
| **Naive Retrieval (Baseline)** | **74.0%** (Realistic) / **100.0%** (Title-Match) | One-shot embedding similarity search. |
| **Agentic Loop (BioRAG)** | **96.0%** (Realistic) / **100.0%** (Title-Match) | Query rewrites + LLM-graded relevance + retries. |

---

## Design Decisions Worth Defending

*   **Domain-Specific Embeddings**: Standard embeddings (like MiniLM) fail on complex clinical synonyms. Pretrained `PubMedBERT` preserves high-fidelity medical representation.
*   **Title Prepending**: Prepending abstract titles to each chunk preserves global context when a vector match lands in the middle of a long abstract body.
*   **Sentence-Boundary Chunking**: Splitting text precisely at sentence boundaries (rather than character counts) prevents cutting off key results or stats in the middle of a sentence.
*   **Multi-Chunk Deduplication by ID**: Candidate pooling deduplicates on unique `chunk_id` rather than `pmid`, allowing multiple chunks of the same paper (e.g. background and results) to be retrieved and passed together to the LLM.
