"""
run_eval.py - CLI evaluation runner

Usage:
    python run_eval.py --dataset eval_dataset.json --output eval_results.json
"""
import json
import pickle
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import FAISS_INDEX_PATH, BM25_INDEX_PATH, CHUNKS_PATH
from embedder import load_faiss_index
from bm25_index import load_bm25_index
from retriever import HybridRetriever, build_context
from generator import generate_answer
from transliteration import normalize_query
from evaluator import evaluate_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_rag():
    faiss_index = load_faiss_index(str(FAISS_INDEX_PATH))
    bm25_index  = load_bm25_index(str(BM25_INDEX_PATH))
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return HybridRetriever(faiss_index, bm25_index, chunks)


def main():
    parser = argparse.ArgumentParser(description="Sanskrit RAG Evaluator")
    parser.add_argument("--dataset", default="eval_dataset.json")
    parser.add_argument("--output",  default="eval_results.json")
    args = parser.parse_args()

    logger.info(f"Loading dataset: {args.dataset}")
    with open(args.dataset, encoding="utf-8") as f:
        samples = json.load(f)

    retriever = load_rag()

    def pipeline(question: str):
        deva_q, _ = normalize_query(question)
        chunks    = retriever.retrieve(deva_q)
        context   = build_context(chunks)
        answer    = generate_answer(deva_q, context)
        return answer, chunks

    logger.info(f"Evaluating {len(samples)} samples…")
    results = evaluate_dataset(samples, pipeline)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"\n{'='*50}")
    logger.info(f"  Evaluation Results")
    logger.info(f"{'='*50}")
    logger.info(f"  Samples:          {results['num_samples']}")
    logger.info(f"  Exact Match:      {results['exact_match']}")
    logger.info(f"  F1 Score:         {results['f1_score']}")
    logger.info(f"  Context Recall:   {results['context_recall']}")
    logger.info(f"  LLM Correctness:  {results['llm_correctness']}")
    logger.info(f"  LLM Groundedness: {results['llm_groundedness']}")
    logger.info(f"  Hallucination-Free:{results['llm_hallucination_free']}")
    logger.info(f"\n  Full results saved → {args.output}")


if __name__ == "__main__":
    main()
