import sys
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field

# Ensure src directory is in sys.path for direct module imports
src_dir = Path(__file__).resolve().parent
root_dir = src_dir.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from config import EMBED_MODEL
from search import get_handles, search
from answer import generate_answer

app = FastAPI(
    title="BioRAG API",
    description="Retrieval and Question-Answering API over PubMed abstracts",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Search query string",
        json_schema_extra={"example": "does metformin reduce cardiovascular risk?"},
    )
    k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of relevant document chunks to return",
    )


class SearchResultItem(BaseModel):
    score: float
    text: str
    pmid: str
    title: str
    journal: str
    year: int
    url: str
    chunk_index: int


class QueryResponse(BaseModel):
    query: str
    k: int
    results: List[SearchResultItem]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    model: str


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> Dict[str, Any]:
    """Check system health, vector database connectivity, and return indexed chunk count."""
    try:
        _, coll = get_handles()
        chunk_count = coll.count()
        return {
            "status": "ok",
            "indexed_chunks": chunk_count,
            "model": EMBED_MODEL,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database or index error: {str(e)}",
        )


def _execute_query(query_text: str, k: int) -> QueryResponse:
    query_text = query_text.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query string must not be empty or whitespace.",
        )
    try:
        hits = search(query_text, k=k)
        results = []
        for hit in hits:
            meta = hit.get("meta", {})
            results.append(
                SearchResultItem(
                    score=round(hit.get("score", 0.0), 4),
                    text=hit.get("text", ""),
                    pmid=str(meta.get("pmid", "")),
                    title=str(meta.get("title", "")),
                    journal=str(meta.get("journal", "")),
                    year=int(meta.get("year")) if (meta.get("year") and str(meta.get("year")).isdigit()) else 0,
                    url=str(meta.get("url", "")),
                    chunk_index=int(meta.get("chunk_index")) if (meta.get("chunk_index") and str(meta.get("chunk_index")).isdigit()) else 0,
                )
            )
        return QueryResponse(query=query_text, k=k, results=results)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval error: {str(e)}",
        )


@app.post("/query", response_model=QueryResponse, tags=["Search"])
def query_post(payload: QueryRequest) -> QueryResponse:
    """POST endpoint to query the PubMed vector index with query string and top_k parameter."""
    return _execute_query(payload.query, payload.k)


@app.get("/query", response_model=QueryResponse, tags=["Search"])
def query_get(
    q: str = Query(..., min_length=1, description="Search query string"),
    k: int = Query(default=5, ge=1, le=50, description="Number of results"),
) -> QueryResponse:
    """GET endpoint to query the PubMed vector index via query parameters."""
    return _execute_query(q, k)


class AnswerRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Question to be answered using the corpus",
        json_schema_extra={"example": "does metformin reduce cardiovascular risk?"},
    )


class AnswerResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    refused: bool
    n_chunks: int


@app.post("/answer", response_model=AnswerResponse, tags=["RAG"])
def answer_post(payload: AnswerRequest) -> AnswerResponse:
    """POST endpoint to query the agentic RAG pipeline and return a cited answer or refusal."""
    try:
        res = generate_answer(payload.query)
        return AnswerResponse(
            query=payload.query,
            answer=res["answer"],
            citations=res["citations"],
            refused=res["refused"],
            n_chunks=res["n_chunks"],
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG error: {str(e)}",
        )
