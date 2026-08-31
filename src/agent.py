"""Phase 4: an agentic retrieval loop, built with LangGraph.

Naive retrieval (search.py) does one embedding lookup and stops. This agent
does three things naive retrieval can't:

  1. REWRITE   - generate 1-2 alternate phrasings of the question before
                 searching, catching cases where the user's wording doesn't
                 match the paper's wording.
  2. RETRIEVE  - search with the original question AND the rewrites, pool
                 all candidates.
  3. GRADE     - ask the LLM, per candidate chunk, "does this actually
                 answer the question?" and discard chunks that were merely
                 similar, not actually relevant.
  4. DECIDE    - if grading didn't surface enough relevant evidence and we
                 haven't hit MAX_REWRITES, loop back to REWRITE with the
                 failure noted. Otherwise, finish.

Requires a free Groq API key: https://console.groq.com/keys
    export GROQ_API_KEY=your_key_here      (or put it in .env)

Usage:
    python src/agent.py "does metformin reduce cardiovascular risk"
"""
import json
import sys
from typing import TypedDict

from groq import Groq
from langgraph.graph import END, StateGraph

from config import AGENT_MODEL, GROQ_API_KEY, MAX_REWRITES, TOP_K
from search import search

if not GROQ_API_KEY:
    print("WARNING: GROQ_API_KEY not set. Get a free key at "
          "https://console.groq.com/keys and put it in .env", file=sys.stderr)

_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


import time

def _llm(prompt, max_tokens=300):
    for attempt in range(5):
        try:
            resp = _client.chat.completions.create(
                model=AGENT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            err_msg = str(e).lower()
            if "rate_limit_exceeded" in err_msg or "429" in err_msg or "rate limit" in err_msg:
                sleep_time = 2 ** attempt
                print(f"  Rate limit hit. Retrying in {sleep_time}s...")
                time.sleep(sleep_time)
            else:
                raise e
    raise RuntimeError("Failed to query LLM after 5 attempts due to rate limits.")


class AgentState(TypedDict):
    question: str
    rewrites: list
    candidates: list      # [{pmid, title, text, score}]
    relevant: list         # candidates that passed grading
    attempts: int
    done: bool


def node_rewrite(state: AgentState) -> AgentState:
    if state["attempts"] == 0:
        # first pass: no rewrite needed yet, just search the original
        state["rewrites"] = []
        return state

    prompt = f"""You are helping search a biomedical literature database.
The question below did not retrieve enough relevant abstracts on the first
try. Write 2 alternative phrasings of the same question using different
clinical/technical vocabulary, one per line, no numbering, no extra text.

Question: {state['question']}"""
    try:
        raw = _llm(prompt)
        state["rewrites"] = [l.strip("- ").strip() for l in raw.splitlines() if l.strip()][:2]
    except Exception as e:
        print(f"  rewrite failed: {e}")
        state["rewrites"] = []
    return state


def node_retrieve(state: AgentState) -> AgentState:
    queries = [state["question"]] + state["rewrites"]
    pool, seen = [], set()
    for q in queries:
        for hit in search(q, k=TOP_K):
            pmid = hit["meta"]["pmid"]
            chunk_id = f"{pmid}::{hit['meta']['chunk_index']}"
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            pool.append({
                "pmid": pmid,
                "title": hit["meta"]["title"],
                "text": hit["text"],
                "score": hit["score"],
            })
    pool.sort(key=lambda h: h["score"], reverse=True)
    state["candidates"] = pool[:TOP_K * 2]
    return state


def node_grade(state: AgentState) -> AgentState:
    if not _client:
        # no API key -- degrade gracefully to "everything passes", so the
        # pipeline still runs end to end for testing
        state["relevant"] = state["candidates"][:TOP_K]
        return state

    relevant = []
    for c in state["candidates"]:
        prompt = f"""Question: {state['question']}

Abstract excerpt: {c['text']}

Does this abstract excerpt help answer the question? Reply with exactly one
word: YES or NO."""
        try:
            verdict = _llm(prompt, max_tokens=5).strip().upper()
        except Exception as e:
            print(f"  grading failed on PMID {c['pmid']}: {e}")
            verdict = "NO"
        if verdict.startswith("Y"):
            relevant.append(c)
    state["relevant"] = relevant[:TOP_K]
    return state


def node_decide(state: AgentState) -> AgentState:
    state["attempts"] += 1
    enough = len(state["relevant"]) >= 1
    state["done"] = enough or state["attempts"] > MAX_REWRITES
    return state


def route(state: AgentState):
    return END if state["done"] else "rewrite"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("rewrite", node_rewrite)
    g.add_node("retrieve", node_retrieve)
    g.add_node("grade", node_grade)
    g.add_node("decide", node_decide)

    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_edge("grade", "decide")
    g.add_conditional_edges("decide", route, {"rewrite": "rewrite", END: END})

    return g.compile()


_graph = None


def agent_retrieve(question, k=TOP_K):
    """Public entry point matching the same shape as eval_retrieval's
    retrieved_pmids(), so it drops into the same eval harness."""
    seen, out = set(), []
    for c in agent_retrieve_full(question, k=k * 2):
        pmid = c["pmid"]
        if pmid not in seen:
            seen.add(pmid)
            out.append(pmid)
        if len(out) >= k:
            break
    return out


def agent_retrieve_full(question, k=TOP_K):
    """Same as agent_retrieve but returns full chunk dicts (pmid, title,
    text, score), not just PMIDs. Phase 5's answer generation needs the
    actual text to ground an answer in, not just which papers matched."""
    global _graph
    if _graph is None:
        _graph = build_graph()

    init: AgentState = {
        "question": question, "rewrites": [], "candidates": [],
        "relevant": [], "attempts": 0, "done": False,
    }
    final = _graph.invoke(init, config={"recursion_limit": 25})

    chunks, seen_chunks = [], set()
    for c in final["relevant"]:
        chunk_key = (c["pmid"], c["text"][:100])
        if chunk_key not in seen_chunks:
            seen_chunks.add(chunk_key)
            chunks.append(c)

    if len(chunks) < k:
        for c in final["candidates"]:
            chunk_key = (c["pmid"], c["text"][:100])
            if chunk_key not in seen_chunks:
                chunks.append(c)
                seen_chunks.add(chunk_key)
            if len(chunks) >= k:
                break
    return chunks[:k]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "does metformin reduce cardiovascular risk"
    print(f"Q: {q}\n")
    pmids = agent_retrieve(q)
    for p in pmids:
        print(f"  PMID {p}  https://pubmed.ncbi.nlm.nih.gov/{p}/")
