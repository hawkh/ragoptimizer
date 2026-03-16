"""
Production-grade RAG evaluation metrics.

Three categories:
1. Retrieval metrics — measure how well the retriever finds relevant chunks
2. Generation metrics — measure answer quality against ground truth
3. Grounding metrics — measure how well the answer is grounded in context
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("ragoptimizer.evaluation.metrics")

# ── Stopwords (used for keyword extraction) ─────────────────────
STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "out", "off",
    "over", "under", "again", "further", "then", "once", "and", "but", "or",
    "nor", "not", "so", "yet", "both", "either", "neither", "each", "every",
    "all", "any", "few", "more", "most", "other", "some", "such", "no",
    "only", "own", "same", "than", "too", "very", "just", "because",
    "if", "when", "where", "how", "what", "which", "who", "whom", "this",
    "that", "these", "those", "it", "its", "he", "she", "they", "them",
    "we", "you", "i", "me", "my", "your", "his", "her", "their", "our",
}


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════

def _tokenize(text: str) -> List[str]:
    """Lowercase, split on non-alphanumeric, return token list (with duplicates)."""
    return re.findall(r"[a-z0-9]+", text.lower())

def _tokenize_no_stop(text: str, max_words: int = 0) -> List[str]:
    """Tokenize and remove stopwords. If max_words > 0, limit output."""
    tokens = [t for t in _tokenize(text) if t not in STOPWORDS and len(t) > 1]
    return tokens[:max_words] if max_words > 0 else tokens

def _get_text(chunk: Dict) -> str:
    """Extract text from a chunk dict."""
    for key in ("text", "content", "page_content", "passage"):
        if key in chunk:
            return str(chunk[key])
    return " ".join(str(v) for v in chunk.values() if isinstance(v, str))

def _ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Generate n-grams from token list."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

def _lcs_length(a: List[str], b: List[str]) -> int:
    """Longest Common Subsequence length (DP)."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    # Space-optimized LCS
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                curr[j] = prev[j-1] + 1
            else:
                curr[j] = max(prev[j], curr[j-1])
        prev = curr
    return prev[n]


# ═══════════════════════════════════════════════════════════════
# 1. RETRIEVAL METRICS
# ═══════════════════════════════════════════════════════════════

def precision_at_k(retrieved: List[Dict], ground_truth: str, k: int = 5) -> float:
    """
    Fraction of top-k retrieved chunks that are relevant.

    Relevance: chunk contains >= 3 non-stopword keywords from ground truth
    (or all keywords if fewer than 3 exist).
    """
    if not retrieved or not ground_truth:
        return 0.0
    keywords = _tokenize_no_stop(ground_truth, max_words=10)
    if not keywords:
        return 0.0
    threshold = min(3, len(keywords))
    keyword_set = set(keywords)
    relevant = 0
    for chunk in retrieved[:k]:
        chunk_tokens = set(_tokenize(_get_text(chunk)))
        if len(chunk_tokens & keyword_set) >= threshold:
            relevant += 1
    return relevant / min(k, len(retrieved))


def recall_at_k(retrieved: List[Dict], ground_truth: str, k: int = 5) -> float:
    """
    Binary recall: is the ground truth findable in the top-k chunks?

    Returns 1.0 if ANY chunk in top-k is relevant, 0.0 otherwise.
    """
    if not retrieved or not ground_truth:
        return 0.0
    keywords = _tokenize_no_stop(ground_truth, max_words=10)
    if not keywords:
        return 0.0
    threshold = min(3, len(keywords))
    keyword_set = set(keywords)
    for chunk in retrieved[:k]:
        chunk_tokens = set(_tokenize(_get_text(chunk)))
        if len(chunk_tokens & keyword_set) >= threshold:
            return 1.0
    return 0.0


def mrr_at_k(retrieved: List[Dict], ground_truth: str, k: int = 5) -> float:
    """
    Mean Reciprocal Rank: 1/rank of the first relevant chunk.
    Returns 0.0 if no relevant chunk in top-k.
    """
    if not retrieved or not ground_truth:
        return 0.0
    keywords = _tokenize_no_stop(ground_truth, max_words=10)
    if not keywords:
        return 0.0
    threshold = min(3, len(keywords))
    keyword_set = set(keywords)
    for rank, chunk in enumerate(retrieved[:k], start=1):
        chunk_tokens = set(_tokenize(_get_text(chunk)))
        if len(chunk_tokens & keyword_set) >= threshold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[Dict], ground_truth: str, k: int = 5) -> float:
    """
    Normalized Discounted Cumulative Gain @ k.

    Relevance is graded 0-2:
      2 = chunk contains >= 5 ground truth keywords
      1 = chunk contains >= 3 ground truth keywords
      0 = chunk contains < 3 ground truth keywords
    """
    if not retrieved or not ground_truth:
        return 0.0
    keywords = _tokenize_no_stop(ground_truth, max_words=10)
    if not keywords:
        return 0.0
    keyword_set = set(keywords)

    # Compute relevance scores
    rels = []
    for chunk in retrieved[:k]:
        chunk_tokens = set(_tokenize(_get_text(chunk)))
        overlap = len(chunk_tokens & keyword_set)
        if overlap >= 5:
            rels.append(2)
        elif overlap >= 3:
            rels.append(1)
        else:
            rels.append(0)

    # DCG
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))

    # Ideal DCG (sort rels descending)
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))

    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(retrieved: List[Dict], ground_truth: str, k: int = 5) -> float:
    """
    Mean Average Precision @ k (for a single query).

    AP = (1/R) * sum_{i=1}^{k} P(i) * rel(i)
    where R = total relevant in top-k, P(i) = precision at position i.
    """
    if not retrieved or not ground_truth:
        return 0.0
    keywords = _tokenize_no_stop(ground_truth, max_words=10)
    if not keywords:
        return 0.0
    threshold = min(3, len(keywords))
    keyword_set = set(keywords)

    relevant_count = 0
    precision_sum = 0.0
    for i, chunk in enumerate(retrieved[:k], start=1):
        chunk_tokens = set(_tokenize(_get_text(chunk)))
        if len(chunk_tokens & keyword_set) >= threshold:
            relevant_count += 1
            precision_sum += relevant_count / i

    return precision_sum / relevant_count if relevant_count > 0 else 0.0


def hit_rate(retrieved: List[Dict], ground_truth: str, k: int = 5) -> float:
    """Alias for recall_at_k. Binary: was there at least one hit?"""
    return recall_at_k(retrieved, ground_truth, k)


def context_relevance(retrieved: List[Dict], ground_truth: str) -> float:
    """
    Fraction of retrieved chunks containing at least one ground truth keyword.
    """
    if not retrieved or not ground_truth:
        return 0.0
    keywords = set(_tokenize_no_stop(ground_truth, max_words=10))
    if not keywords:
        return 0.0
    relevant = sum(
        1 for c in retrieved
        if set(_tokenize(_get_text(c))) & keywords
    )
    return relevant / len(retrieved)


# ═══════════════════════════════════════════════════════════════
# 2. GENERATION METRICS
# ═══════════════════════════════════════════════════════════════

def token_f1(prediction: str, reference: str) -> float:
    """
    Token-level F1 score (order-independent, frequency-aware).

    Unlike set-based ROUGE-1, this counts token frequencies:
    "the cat cat" vs "the cat" → precision < 1.0 because extra "cat".
    """
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)

    # Intersection count (min of each token's count)
    common = sum((pred_counter & ref_counter).values())

    precision = common / sum(pred_counter.values())
    recall = common / sum(ref_counter.values())

    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    """Exact string match after normalization. Returns 1.0 or 0.0."""
    norm_pred = " ".join(_tokenize(prediction))
    norm_ref = " ".join(_tokenize(reference))
    return 1.0 if norm_pred == norm_ref else 0.0


def rouge1_f1(prediction: str, reference: str) -> float:
    """ROUGE-1 F1: unigram overlap (set-based)."""
    pred_tokens = set(_tokenize(prediction))
    ref_tokens = set(_tokenize(reference))
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = pred_tokens & ref_tokens
    p = len(overlap) / len(pred_tokens)
    r = len(overlap) / len(ref_tokens)
    return 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0


def rouge2_f1(prediction: str, reference: str) -> float:
    """ROUGE-2 F1: bigram overlap."""
    pred_bigrams = set(_ngrams(_tokenize(prediction), 2))
    ref_bigrams = set(_ngrams(_tokenize(reference), 2))
    if not pred_bigrams or not ref_bigrams:
        return 0.0
    overlap = pred_bigrams & ref_bigrams
    p = len(overlap) / len(pred_bigrams)
    r = len(overlap) / len(ref_bigrams)
    return 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0


def rougeL_f1(prediction: str, reference: str) -> float:
    """ROUGE-L F1: longest common subsequence based."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    p = lcs / len(pred_tokens)
    r = lcs / len(ref_tokens)
    return 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0


# ═══════════════════════════════════════════════════════════════
# 3. GROUNDING METRICS
# ═══════════════════════════════════════════════════════════════

def back_reference_score(answer: str, chunks: List[Dict]) -> float:
    """
    Citation accuracy: does the answer cite real pages/sections from context?

    Extracts page numbers (after "page"/"pg") and section-like phrases
    from the answer, validates against chunk metadata.
    Returns fraction of valid citations (0.0 to 1.0).
    Returns 0.0 if no citations found.
    """
    if not answer or not chunks:
        return 0.0

    # Extract page citations
    cited_pages = [int(m.group(1)) for m in re.finditer(r"\b(?:page|pg)\.?\s*(\d+)", answer, re.IGNORECASE)]

    # Extract section-like phrases (2+ capitalized words)
    cited_sections = re.findall(r"(?:[A-Z][a-zA-Z]+(?:\s+(?:in|of|and|the|for)\s+)?(?:[A-Z][a-zA-Z]+)+)", answer)

    total = len(cited_pages) + len(cited_sections)
    if total == 0:
        return 0.0

    # Ground truth from chunks
    chunk_pages = set()
    chunk_sections = []
    for c in chunks:
        page = c.get("page") or c.get("page_number")
        if page is not None:
            try:
                chunk_pages.add(int(page))
            except (ValueError, TypeError):
                pass
        section = c.get("section") or c.get("title")
        if section and isinstance(section, str):
            chunk_sections.append(section.lower())

    valid = 0
    for p in cited_pages:
        if p in chunk_pages:
            valid += 1

    for cited in cited_sections:
        cited_words = set(cited.lower().split())
        for cs in chunk_sections:
            cs_words = set(cs.split())
            if not cs_words:
                continue
            overlap = len(cited_words & cs_words)
            if overlap / max(len(cited_words), len(cs_words)) > 0.5:
                valid += 1
                break

    return valid / total


def answer_completeness(prediction: str, reference: str) -> float:
    """
    What fraction of the reference answer's key concepts appear in the prediction?
    Uses non-stopword tokens from reference as "concepts".
    """
    ref_concepts = set(_tokenize_no_stop(reference))
    if not ref_concepts:
        return 0.0
    pred_tokens = set(_tokenize(prediction))
    covered = len(ref_concepts & pred_tokens)
    return covered / len(ref_concepts)


def answer_conciseness(prediction: str, reference: str) -> float:
    """
    Ratio of reference length to prediction length (capped at 1.0).
    Score of 1.0 = answer is as concise or more concise than reference.
    Score < 1.0 = answer is verbose (too long relative to reference).
    """
    pred_len = len(_tokenize(prediction))
    ref_len = len(_tokenize(reference))
    if pred_len == 0:
        return 0.0
    return min(1.0, ref_len / pred_len)


# ═══════════════════════════════════════════════════════════════
# AGGREGATE: compute all metrics at once
# ═══════════════════════════════════════════════════════════════

def compute_all_metrics(
    question: str,
    answer: str,
    reference: str,
    retrieved_chunks: List[Dict],
    k: int = 5,
) -> Dict[str, float]:
    """
    Compute ALL deterministic metrics for a single QA evaluation.

    Returns dict with keys:
        Retrieval: precision_at_k, recall_at_k, mrr_at_k, ndcg_at_k, map_at_k,
                   hit_rate, context_relevance
        Generation: token_f1, exact_match, rouge1_f1, rouge2_f1, rougeL_f1
        Grounding: back_reference, answer_completeness, answer_conciseness
    """
    return {
        # Retrieval
        f"precision_at_{k}": precision_at_k(retrieved_chunks, reference, k),
        f"recall_at_{k}": recall_at_k(retrieved_chunks, reference, k),
        "recall_at_k": recall_at_k(retrieved_chunks, reference, k),  # alias
        f"mrr_at_{k}": mrr_at_k(retrieved_chunks, reference, k),
        "mrr_at_k": mrr_at_k(retrieved_chunks, reference, k),  # alias
        f"ndcg_at_{k}": ndcg_at_k(retrieved_chunks, reference, k),
        f"map_at_{k}": map_at_k(retrieved_chunks, reference, k),
        "hit_rate": hit_rate(retrieved_chunks, reference, k),
        "context_relevance": context_relevance(retrieved_chunks, reference),
        # Generation
        "token_f1": token_f1(answer, reference),
        "exact_match": exact_match(answer, reference),
        "rouge1_f1": rouge1_f1(answer, reference),
        "rouge2_f1": rouge2_f1(answer, reference),
        "rougeL_f1": rougeL_f1(answer, reference),
        # Grounding
        "back_reference": back_reference_score(answer, retrieved_chunks),
        "answer_completeness": answer_completeness(answer, reference),
        "answer_conciseness": answer_conciseness(answer, reference),
    }
