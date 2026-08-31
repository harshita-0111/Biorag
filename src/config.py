"""Central configuration. Every tunable lives here so experiments are reproducible."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

ABSTRACTS_PATH = DATA_DIR / "abstracts.jsonl"
CHROMA_DIR = DATA_DIR / "chroma"

# --- PubMed fetch settings -------------------------------------------------
# Optional but recommended: get a free key at
# https://account.ncbi.nlm.nih.gov/settings/  -> raises rate limit 3/s -> 10/s
NCBI_API_KEY = os.getenv("NCBI_API_KEY")
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "your.email@example.com")
NCBI_TOOL = "biorag-student-project"

# Topic scope. Narrow beats broad: a focused corpus retrieves better and is
# far easier to defend in an interview.
SEARCH_QUERY = (
    '("type 2 diabetes"[Title/Abstract] OR "insulin resistance"[Title/Abstract]) '
    'AND hasabstract[text] AND english[Language] '
    'AND ("2015"[Date - Publication] : "2025"[Date - Publication])'
)
TARGET_DOCS = 2000
EFETCH_BATCH = 200  # PMIDs per efetch call

# --- Chunking --------------------------------------------------------------
CHUNK_SIZE = 900       # characters
CHUNK_OVERLAP = 150    # characters

# --- Embeddings ------------------------------------------------------------
# Domain-specific model. Trained on PubMed, so it beats generic MiniLM here --
# and "I chose a domain-tuned embedding model" is a real interview answer.
EMBED_MODEL = "NeuML/pubmedbert-base-embeddings"
EMBED_BATCH = 64

COLLECTION_NAME = "pubmed_abstracts"

# --- Phase 3: eval set ------------------------------------------------------
PUBMEDQA_ABSTRACTS_PATH = DATA_DIR / "pubmedqa_abstracts.jsonl"
EVAL_SET_PATH = DATA_DIR / "eval_set.jsonl"
MERGED_ABSTRACTS_PATH = DATA_DIR / "merged_abstracts.jsonl"
N_EVAL_QUESTIONS = 50
TOP_K = 5  # how many chunks retrieval returns per query -- the "top 5" in hit rate

# --- Phase 4: agent ----------------------------------------------------------
# Free tier at https://console.groq.com/keys -- she already used Groq in her
# LLM Regression Evaluation Pipeline project, so this is a continuation, not
# a new dependency to explain in an interview.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
AGENT_MODEL = "groq/compound-mini"
MAX_REWRITES = 2
