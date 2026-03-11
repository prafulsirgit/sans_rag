"""
evaluator.py - Evaluation framework:
  1. LLM-as-Judge (correctness, groundedness, hallucination)
  2. Automated metrics: Exact Match, F1 Score, Context Recall
"""
import re
import json
import logging
from typing import List, Dict, Tuple

from groq import Groq
from config import GROQ_API_KEY, LLM_MODEL

logger = logging.getLogger(__name__)


# ─── Automated Metrics ────────────────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, normalize whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[।॥,.!?;:\-–—()\[\]{}\"']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_text(prediction) == normalize_text(ground_truth))


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = set(normalize_text(prediction).split())
    gold_tokens = set(normalize_text(ground_truth).split())
    if not pred_tokens or not gold_tokens:
        return 0.0
    common    = pred_tokens & gold_tokens
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def context_recall(ground_truth: str, retrieved_chunks: List[str]) -> float:
    """
    Proportion of ground-truth tokens found in any retrieved chunk.
    """
    gold_tokens  = set(normalize_text(ground_truth).split())
    context_text = normalize_text(" ".join(retrieved_chunks))
    ctx_tokens   = set(context_text.split())
    if not gold_tokens:
        return 0.0
    matched = gold_tokens & ctx_tokens
    return len(matched) / len(gold_tokens)


# ─── LLM-as-Judge ─────────────────────────────────────────────────────────────

JUDGE_PROMPT = """You are an expert Sanskrit evaluator. Assess the following Q&A exchange.

Question: {question}
Context provided to the model: {context}
Model Answer: {answer}
Reference Answer (ground truth): {reference}

Rate the answer on three dimensions (0–5 each):
1. Correctness: Is the answer factually correct compared to the reference?
2. Groundedness: Is the answer fully supported by the provided context?
3. Hallucination: Does the answer contain information NOT present in the context? (0 = heavy hallucination, 5 = no hallucination)

Respond ONLY as valid JSON (no markdown):
{{"correctness": <0-5>, "groundedness": <0-5>, "hallucination_free": <0-5>, "reasoning": "<brief reason>"}}"""


def llm_judge(
    question:  str,
    context:   str,
    answer:    str,
    reference: str,
) -> Dict:
    """Run LLM-as-Judge evaluation. Returns dict with scores."""
    if not GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set; skipping LLM judge.")
        return {"error": "API key not set"}

    client = Groq(api_key=GROQ_API_KEY)
    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context[:2000],  
        answer=answer,
        reference=reference,
    )
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        raw  = resp.choices[0].message.content.strip()
        # Strip markdown code fences if present
        raw  = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        data = json.loads(raw)
        return data
    except Exception as e:
        logger.error(f"LLM judge error: {e}")
        return {"error": str(e)}


# ─── Full Evaluation Runner ────────────────────────────────────────────────────

def evaluate_dataset(
    samples: List[Dict],
    rag_pipeline,            # callable: question → (answer, retrieved_chunks)
) -> Dict:
    """
    Evaluate the RAG system on a list of samples.
    Each sample: {"question": str, "ground_truth": str}
    Returns aggregate metrics.
    """
    results = []
    em_scores, f1_scores, recall_scores = [], [], []
    judge_scores = {"correctness": [], "groundedness": [], "hallucination_free": []}

    for i, sample in enumerate(samples):
        q  = sample["question"]
        gt = sample["ground_truth"]

        logger.info(f"Evaluating sample {i+1}/{len(samples)}: {q[:60]}…")
        answer, chunks = rag_pipeline(q)
        chunk_texts    = [c.get("text", "") for c in chunks]

        em  = exact_match(answer, gt)
        f1  = token_f1(answer, gt)
        rec = context_recall(gt, chunk_texts)

        em_scores.append(em)
        f1_scores.append(f1)
        recall_scores.append(rec)

        # LLM judge
        context_str = "\n".join(chunk_texts)
        judge       = llm_judge(q, context_str, answer, gt)
        for key in ("correctness", "groundedness", "hallucination_free"):
            if key in judge:
                judge_scores[key].append(judge[key])

        results.append({
            "question":       q,
            "ground_truth":   gt,
            "answer":         answer,
            "exact_match":    em,
            "f1":             round(f1, 4),
            "context_recall": round(rec, 4),
            "llm_judge":      judge,
        })

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    summary = {
        "num_samples":      len(samples),
        "exact_match":      avg(em_scores),
        "f1_score":         avg(f1_scores),
        "context_recall":   avg(recall_scores),
        "llm_correctness":  avg(judge_scores["correctness"]),
        "llm_groundedness": avg(judge_scores["groundedness"]),
        "llm_hallucination_free": avg(judge_scores["hallucination_free"]),
        "details":          results,
    }
    return summary
