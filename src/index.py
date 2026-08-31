"""Step 2: chunk abstracts, embed them, store in a persistent Chroma collection.

Usage:
    python src/index.py
"""
import json

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    ABSTRACTS_PATH,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBED_BATCH,
    EMBED_MODEL,
    MERGED_ABSTRACTS_PATH,
)

# Phase 1 indexes ABSTRACTS_PATH alone. Once merge_corpus.py has run (Phase 3),
# index from the merged file instead so PubMedQA's ground-truth abstracts are
# searchable alongside the topic-search distractors. Re-run this script after
# merging -- it fully rebuilds the collection each time, so it's safe to re-run.
SOURCE_PATH = MERGED_ABSTRACTS_PATH if MERGED_ABSTRACTS_PATH.exists() else ABSTRACTS_PATH


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Sliding-window chunker that prefers to break on sentence boundaries."""
    if len(text) <= size:
        return [text]

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # back off to the last sentence end inside the window
            window = text[start:end]
            for sep in (". ", "\n", "; "):
                cut = window.rfind(sep)
                if cut > size * 0.5:
                    end = start + cut + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def load_records():
    with open(SOURCE_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    records = load_records()
    print(f"Loaded {len(records)} abstracts from {SOURCE_PATH.name}.")

    ids, docs, metas = [], [], []
    for rec in records:
        # Prepending the title gives each chunk standalone context -- measurably
        # improves retrieval when a chunk comes from the middle of an abstract.
        for i, chunk in enumerate(chunk_text(rec["abstract"])):
            ids.append(f"{rec['pmid']}::{i}")
            docs.append(f"{rec['title']}\n\n{chunk}")
            metas.append({
                "pmid": rec["pmid"],
                "title": rec["title"],
                "journal": rec["journal"],
                "year": rec["year"],
                "url": rec["url"],
                "chunk_index": i,
            })

    print(f"Produced {len(docs)} chunks ({len(docs)/max(len(records),1):.2f} per abstract).")

    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    embeddings = model.encode(
        docs,
        batch_size=EMBED_BATCH,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    coll = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    B = 2000
    for i in tqdm(range(0, len(docs), B), desc="chroma add"):
        coll.add(
            ids=ids[i:i + B],
            documents=docs[i:i + B],
            embeddings=embeddings[i:i + B],
            metadatas=metas[i:i + B],
        )

    print(f"\nIndexed {coll.count()} chunks into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
