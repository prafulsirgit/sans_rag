"""
config.py - Central configuration for Sanskrit RAG Chatbot
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "data"
EMBEDDINGS_DIR  = BASE_DIR / "embeddings"
FAISS_INDEX_PATH = EMBEDDINGS_DIR / "faiss_index"
BM25_INDEX_PATH  = EMBEDDINGS_DIR / "bm25_index.pkl"
CHUNKS_PATH      = EMBEDDINGS_DIR / "chunks.pkl"

DATA_DIR.mkdir(exist_ok=True)
EMBEDDINGS_DIR.mkdir(exist_ok=True)

# ─── Embedding Model ──────────────────────────────────────────────────────────
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150

# ─── Retrieval ────────────────────────────────────────────────────────────────
TOP_K_FAISS  = 5
TOP_K_BM25   = 5
TOP_K_FINAL  = 5
FAISS_WEIGHT = 0.6
BM25_WEIGHT  = 0.4

# ─── LLM ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL    = "llama-3.1-8b-instant"   # Groq-hosted LLaMA 3.1
MAX_TOKENS   = 1024
TEMPERATURE  = 0.1

# ─── Prompt ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Sanskrit scholar assistant. Answer questions ONLY using the provided context.
Rules:
1. Answer ONLY in Sanskrit (Devanagari script).
2. Use ONLY information from the context. Do NOT add external knowledge.
3. If the answer is not found in the context, reply exactly: न ज्ञायते
4. Be concise and accurate.
5. Do not translate or explain — respond in Sanskrit only."""

USER_PROMPT_TEMPLATE = """Context:
{context}

Question: {question}

Answer in Sanskrit:"""
