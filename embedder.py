"""
embedder.py - Generate embeddings with multilingual-e5-base and build FAISS index
"""
import logging
import numpy as np
import faiss
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

_model: SentenceTransformer = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: List[str], batch_size: int = 32, prefix: str = "passage") -> np.ndarray:
    """
    Embed a list of texts.
    multilingual-e5 expects "query: " or "passage: " prefix.
    """
    model = get_model()
    prefixed = [f"{prefix}: {t}" for t in texts]
    embeddings = model.encode(
        prefixed,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")


def embed_query(query: str) -> np.ndarray:
    """Embed a single query with query prefix."""
    return embed_texts([query], prefix="query")[0]


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product (cosine similarity) index.
    Embeddings must be L2-normalized (which SentenceTransformer does automatically).
    """
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info(f"FAISS index built with {index.ntotal} vectors (dim={dim})")
    return index


def save_faiss_index(index: faiss.IndexFlatIP, path: str) -> None:
    faiss.write_index(index, str(path))
    logger.info(f"FAISS index saved → {path}")


def load_faiss_index(path: str) -> faiss.IndexFlatIP:
    index = faiss.read_index(str(path))
    logger.info(f"FAISS index loaded from {path} ({index.ntotal} vectors)")
    return index
