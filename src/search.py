"""Step 3: sanity-check retrieval before building anything on top of it.

Usage:
    python src/search.py "does metformin reduce cardiovascular risk?"
    python src/search.py            # interactive mode
"""
import sys

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL

_model = None
_coll = None


def get_handles():
    global _model, _coll
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _coll = client.get_collection(COLLECTION_NAME)
    return _model, _coll


def search(query, k=5):
    model, coll = get_handles()
    vec = model.encode([query], normalize_embeddings=True).tolist()
    res = coll.query(query_embeddings=vec, n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "meta": meta, "score": 1 - dist})
    return hits


def show(query, k=5):
    print(f"\nQ: {query}\n" + "-" * 70)
    for i, h in enumerate(search(query, k), 1):
        m = h["meta"]
        print(f"\n[{i}] score={h['score']:.3f}  PMID {m['pmid']} ({m['year']})")
        print(f"    {m['title'][:100]}")
        print(f"    {h['text'][:280].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        while True:
            q = input("\nquery> ").strip()
            if q.lower() in {"", "q", "quit", "exit"}:
                break
            show(q)
