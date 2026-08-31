"""Phase 5: turn retrieved chunks into an actual answer -- grounded in the
retrieved text, citing PMIDs inline, and REFUSING rather than guessing when
the evidence doesn't support a confident answer.

This is the piece that makes the difference between "a search engine" and
"a question-answering system". The refusal path is not an edge case to
handle later -- it's the main thing that separates a demo from something
you'd trust: a RAG system that always answers, even off weak or absent
evidence, is more dangerous than one that says "I don't know."

Usage:
    python src/answer.py "does metformin reduce cardiovascular risk"
"""
import sys

from agent import agent_retrieve_full
from config import AGENT_MODEL, GROQ_API_KEY
from groq import Groq

_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Below this many relevant chunks, we refuse outright rather than let the
# LLM stretch thin evidence into a confident-sounding answer.
MIN_CHUNKS_TO_ANSWER = 1

REFUSAL = (
    "I don't have enough relevant literature in this corpus to answer that "
    "confidently. Try rephrasing, or narrow the question to a topic closer "
    "to what's indexed."
)

SYSTEM_PROMPT = """You are a biomedical literature assistant. You answer
ONLY using the abstract excerpts provided below -- never your own
background knowledge. Rules:

1. Every factual claim must be immediately followed by its source, like
   [PMID:12345]. Use only PMIDs that appear in the excerpts given to you.
2. If the excerpts don't actually contain an answer to the question, say so
   explicitly instead of guessing -- do not fill gaps with outside knowledge.
3. Be concise: 3-5 sentences unless the question genuinely needs more.
4. Do not editorialize about whether the evidence is "strong" or "weak" --
   just report what the literature says and let the citations carry the
   confidence signal."""


def build_context(chunks):
    parts = []
    for c in chunks:
        parts.append(f"[PMID:{c['pmid']}] {c['title']}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(question, chunks=None):
    """Returns {"answer": str, "citations": [pmid,...], "refused": bool,
    "n_chunks": int}. Pass chunks explicitly to answer against a fixed
    retrieval result (e.g. from eval); otherwise it calls the Phase 4 agent."""
    if chunks is None:
        chunks = agent_retrieve_full(question)

    if len(chunks) < MIN_CHUNKS_TO_ANSWER:
        return {"answer": REFUSAL, "citations": [], "refused": True, "n_chunks": 0}

    if not _client:
        return {
            "answer": "GROQ_API_KEY not set -- cannot generate an answer. "
                      f"Retrieved {len(chunks)} relevant abstract(s); see citations.",
            "citations": [c["pmid"] for c in chunks],
            "refused": True,
            "n_chunks": len(chunks),
        }

    context = build_context(chunks)
    prompt = f"Question: {question}\n\nAbstract excerpts:\n\n{context}\n\nAnswer:"

    import time
    text = None
    for attempt in range(5):
        try:
            resp = _client.chat.completions.create(
                model=AGENT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=400,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            break
        except Exception as e:
            err_msg = str(e).lower()
            if "rate_limit_exceeded" in err_msg or "429" in err_msg or "rate limit" in err_msg:
                sleep_time = 2 ** attempt
                print(f"  Answer generation rate limit hit. Retrying in {sleep_time}s...")
                time.sleep(sleep_time)
            else:
                return {"answer": f"Generation failed: {e}", "citations": [], "refused": True, "n_chunks": len(chunks)}
    
    if text is None:
        return {"answer": "Generation failed due to rate limits.", "citations": [], "refused": True, "n_chunks": len(chunks)}

    # A model that says it can't answer despite having chunks is a valid
    # refusal too -- surface it as one rather than a normal answer.
    refused = any(p in text.lower() for p in ("don't have enough", "cannot answer", "does not contain"))
    cited = [c["pmid"] for c in chunks if f"PMID:{c['pmid']}" in text]

    return {"answer": text, "citations": cited, "refused": refused, "n_chunks": len(chunks)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "does metformin reduce cardiovascular risk"
    print(f"Q: {q}\n")
    result = generate_answer(q)
    print(result["answer"])
    print(f"\n{'REFUSED' if result['refused'] else 'ANSWERED'} "
          f"| {result['n_chunks']} chunks retrieved | "
          f"{len(result['citations'])} cited")
    for pmid in result["citations"]:
        print(f"  https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
