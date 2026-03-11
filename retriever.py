"""
retriever.py - Hybrid retrieval: weighted combination of FAISS (semantic) + BM25 (keyword)
"""
import logging
import numpy as np
import faiss
from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi

from config import TOP_K_FAISS, TOP_K_BM25, TOP_K_FINAL, FAISS_WEIGHT, BM25_WEIGHT
from embedder import embed_query
from bm25_index import bm25_search

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        faiss_index: faiss.IndexFlatIP,
        bm25_index:  BM25Okapi,
        chunks:      List[Dict],
    ):
        self.faiss_index = faiss_index
        self.bm25_index  = bm25_index
        self.chunks      = chunks

    def _faiss_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        query_vec = embed_query(query).reshape(1, -1)
        scores, indices = self.faiss_index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((int(idx), float(score)))
        return results  # scores already normalized (inner product of L2-normed vecs ∈ [-1,1])

    def retrieve(self, query: str) -> List[Dict]:
        """
        Perform hybrid retrieval and return top chunks with scores.
        Hybrid Score = FAISS_WEIGHT × faiss_score + BM25_WEIGHT × bm25_score
        """
        faiss_results = self._faiss_search(query, TOP_K_FAISS)
        bm25_results  = bm25_search(self.bm25_index, query, TOP_K_BM25)

        # Merge scores into a dict: {chunk_idx: hybrid_score}
        score_map: Dict[int, float] = {}

        # Normalize FAISS scores from cosine similarity to [0,1]
        if faiss_results:
            max_f = max(s for _, s in faiss_results) or 1.0
            for idx, score in faiss_results:
                norm_score = (score + 1) / 2   # shift [-1,1] → [0,1]
                score_map[idx] = score_map.get(idx, 0.0) + FAISS_WEIGHT * norm_score

        for idx, score in bm25_results:
            score_map[idx] = score_map.get(idx, 0.0) + BM25_WEIGHT * score

        # Sort by hybrid score descending
        ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:TOP_K_FINAL]

        results = []
        for idx, hybrid_score in ranked:
            if 0 <= idx < len(self.chunks):
                chunk = self.chunks[idx].copy()
                chunk["score"] = round(hybrid_score, 4)
                results.append(chunk)

        logger.info(f"Hybrid retrieval: {len(results)} chunks returned")
        return results


def build_context(retrieved_chunks: List[Dict]) -> str:
    """Concatenate retrieved chunks into a single context string."""
    parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk.get("source", "unknown")
        text   = chunk.get("text", "").strip()
        parts.append(f"[{i}] ({source})\n{text}")
    return "\n\n".join(parts)
