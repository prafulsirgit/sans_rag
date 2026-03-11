"""
ingest.py - Offline pipeline: load → chunk → embed → index (FAISS + BM25)

Run once before starting the server:
    python ingest.py
"""
import pickle
import logging
import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_DIR, FAISS_INDEX_PATH, BM25_INDEX_PATH, CHUNKS_PATH
from document_loader import load_documents
from chunker import chunk_documents
from embedder import embed_texts, build_faiss_index, save_faiss_index
from bm25_index import build_bm25_index, save_bm25_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def ingest():
    logger.info("=" * 60)
    logger.info("  Sanskrit RAG — Offline Ingestion Pipeline")
    logger.info("=" * 60)

    # ── Step 1: Load Documents ────────────────────────────────────
    logger.info("\n[1/5] Loading documents from: %s", DATA_DIR)
    docs = load_documents(DATA_DIR)
    if not docs:
        logger.error(
            "No documents found in '%s'.\n"
            "Please add .txt, .pdf, or .docx Sanskrit files to that folder.",
            DATA_DIR,
        )
        sys.exit(1)
    logger.info("  Loaded %d document(s).", len(docs))

    # ── Step 2: Chunk ─────────────────────────────────────────────
    logger.info("\n[2/5] Chunking documents (size=800, overlap=150)…")
    chunks = chunk_documents(docs)
    logger.info("  Created %d chunks.", len(chunks))

    # Save chunks (needed at query time)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    logger.info("  Chunks saved → %s", CHUNKS_PATH)

    # ── Step 3: Embed ─────────────────────────────────────────────
    logger.info("\n[3/5] Generating embeddings (intfloat/multilingual-e5-base)…")
    texts      = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, prefix="passage")
    logger.info("  Embeddings shape: %s", embeddings.shape)

    # ── Step 4: FAISS Index ───────────────────────────────────────
    logger.info("\n[4/5] Building FAISS index…")
    faiss_index = build_faiss_index(embeddings)
    save_faiss_index(faiss_index, str(FAISS_INDEX_PATH))

    # ── Step 5: BM25 Index ────────────────────────────────────────
    logger.info("\n[5/5] Building BM25 keyword index…")
    bm25_index = build_bm25_index(texts)
    save_bm25_index(bm25_index, str(BM25_INDEX_PATH))

    logger.info("\n✓ Ingestion complete! Indexes saved to: %s", DATA_DIR.parent / "embeddings")


if __name__ == "__main__":
    ingest()
