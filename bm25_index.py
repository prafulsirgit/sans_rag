"""
bm25_index.py - BM25 keyword retrieval using rank-bm25
"""
import re
import pickle
import logging
from typing import List, Tuple
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def tokenize_sanskrit(text: str) -> List[str]:
    """
    Simple tokenizer: split on whitespace and punctuation.
    Works for both Devanagari and Latin scripts.
    """
    text   = text.strip()
    tokens = re.split(r"[\s।॥,.\-–—;:!?()\[\]{}/\\\"']+", text)
    return [t for t in tokens if t]


def build_bm25_index(chunks: List[str]) -> BM25Okapi:
    tokenized = [tokenize_sanskrit(c) for c in chunks]
    index     = BM25Okapi(tokenized)
    logger.info(f"BM25 index built with {len(chunks)} documents")
    return index


def save_bm25_index(index: BM25Okapi, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(index, f)
    logger.info(f"BM25 index saved → {path}")


def load_bm25_index(path: str) -> BM25Okapi:
    with open(path, "rb") as f:
        index = pickle.load(f)
    logger.info(f"BM25 index loaded from {path}")
    return index


def bm25_search(index: BM25Okapi, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
    """
    Search BM25 index.
    Returns list of (chunk_index, score) sorted descending.
    """
    tokens = tokenize_sanskrit(query)
    scores = index.get_scores(tokens)

    # Normalize scores to [0, 1]
    max_score = max(scores) if max(scores) > 0 else 1.0
    norm      = scores / max_score

    top_indices = norm.argsort()[::-1][:top_k]
    return [(int(i), float(norm[i])) for i in top_indices]
