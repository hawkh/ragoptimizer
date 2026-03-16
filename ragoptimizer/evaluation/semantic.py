"""
Embedding-based semantic similarity metrics for RAG evaluation.

Uses the same Ollama embedding model as the RAG pipeline to compute
cosine similarity between texts. This captures semantic meaning that
keyword-based metrics miss entirely.

Example: "photosynthesis converts light to energy" vs "plants use sunlight to make food"
  - keyword overlap: ~0.15 (almost no shared words)
  - semantic similarity: ~0.85 (same meaning)
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Dict, List, Optional

import numpy as np
import requests

logger = logging.getLogger("ragoptimizer.evaluation.semantic")


def _embed_text(
    text: str,
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> Optional[np.ndarray]:
    """Embed a single text via Ollama API. Returns 1D numpy array or None on failure."""
    try:
        resp = requests.post(
            f"{base_url}/api/embed",
            json={"model": model, "input": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        # Ollama returns {"embeddings": [[...]]}
        embedding = data.get("embeddings", [[]])[0]
        if not embedding:
            return None
        return np.array(embedding, dtype=np.float32)
    except Exception as e:
        logger.warning("Embedding failed for text (len=%d): %s", len(text), e)
        return None


def _embed_batch(
    texts: List[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> List[Optional[np.ndarray]]:
    """Embed multiple texts. Returns list of arrays (None for failures)."""
    results = []
    for text in texts:
        results.append(_embed_text(text, model, base_url))
    return results


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors. Returns 0.0 if either is zero."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class SemanticSimilarity:
    """
    Compute semantic similarity between texts using embeddings.

    Uses the same Ollama embedding model as the RAG pipeline for consistency.
    All scores are cosine similarity in range [-1.0, 1.0], clamped to [0.0, 1.0].
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url
        self._cache: Dict[str, np.ndarray] = {}  # text hash -> embedding

    def _get_embedding(self, text: str) -> Optional[np.ndarray]:
        """Get embedding with caching."""
        key = hashlib.sha256(text.encode()).hexdigest()[:16]
        if key in self._cache:
            return self._cache[key]
        emb = _embed_text(text, self.model, self.base_url)
        if emb is not None:
            self._cache[key] = emb
        return emb

    def answer_similarity(self, answer: str, reference: str) -> float:
        """
        Semantic similarity between generated answer and ground truth reference.

        This is the single most important semantic metric -- it captures whether
        the answer means the same thing as the reference, even with completely
        different wording.

        Returns 0.0-1.0 (clamped cosine similarity).
        Returns 0.0 if embedding fails.
        """
        if not answer.strip() or not reference.strip():
            return 0.0
        emb_a = self._get_embedding(answer)
        emb_r = self._get_embedding(reference)
        if emb_a is None or emb_r is None:
            return 0.0
        return max(0.0, _cosine_similarity(emb_a, emb_r))

    def context_answer_similarity(self, answer: str, chunks: List[Dict]) -> float:
        """
        Average semantic similarity between the answer and each retrieved chunk.

        High score = answer is semantically grounded in the context.
        Low score = answer may be hallucinated or off-topic.
        """
        if not answer.strip() or not chunks:
            return 0.0
        emb_a = self._get_embedding(answer)
        if emb_a is None:
            return 0.0

        sims = []
        for chunk in chunks:
            text = chunk.get("text", chunk.get("content", ""))
            if not text.strip():
                continue
            emb_c = self._get_embedding(text)
            if emb_c is not None:
                sims.append(max(0.0, _cosine_similarity(emb_a, emb_c)))

        return float(np.mean(sims)) if sims else 0.0

    def question_answer_similarity(self, question: str, answer: str) -> float:
        """
        Semantic similarity between question and answer.

        Moderate correlation with answer relevancy -- an answer should be
        somewhat similar to the question (it addresses the same topic).
        Very high similarity might indicate the answer just repeats the question.
        """
        if not question.strip() or not answer.strip():
            return 0.0
        emb_q = self._get_embedding(question)
        emb_a = self._get_embedding(answer)
        if emb_q is None or emb_a is None:
            return 0.0
        return max(0.0, _cosine_similarity(emb_q, emb_a))

    def semantic_recall_at_k(
        self,
        question: str,
        chunks: List[Dict],
        reference: str,
        k: int = 5,
        threshold: float = 0.7,
    ) -> float:
        """
        Semantic recall: is any chunk in top-k semantically similar to the reference?

        Unlike keyword recall_at_k which misses paraphrases, this catches chunks
        that say the same thing in different words.

        Args:
            question: The query (unused, kept for API consistency)
            chunks: Retrieved chunks
            reference: Ground truth answer
            k: Top-k to consider
            threshold: Similarity threshold for "relevant" (default 0.7)

        Returns 1.0 if any chunk exceeds threshold, 0.0 otherwise.
        """
        if not chunks or not reference.strip():
            return 0.0
        emb_r = self._get_embedding(reference)
        if emb_r is None:
            return 0.0
        for chunk in chunks[:k]:
            text = chunk.get("text", chunk.get("content", ""))
            if not text.strip():
                continue
            emb_c = self._get_embedding(text)
            if emb_c is not None:
                sim = max(0.0, _cosine_similarity(emb_r, emb_c))
                if sim >= threshold:
                    return 1.0
        return 0.0

    def semantic_precision_at_k(
        self,
        chunks: List[Dict],
        reference: str,
        k: int = 5,
        threshold: float = 0.7,
    ) -> float:
        """
        Semantic precision: fraction of top-k chunks semantically similar to reference.
        """
        if not chunks or not reference.strip():
            return 0.0
        emb_r = self._get_embedding(reference)
        if emb_r is None:
            return 0.0
        relevant = 0
        considered = min(k, len(chunks))
        for chunk in chunks[:k]:
            text = chunk.get("text", chunk.get("content", ""))
            if not text.strip():
                continue
            emb_c = self._get_embedding(text)
            if emb_c is not None:
                sim = max(0.0, _cosine_similarity(emb_r, emb_c))
                if sim >= threshold:
                    relevant += 1
        return relevant / considered if considered > 0 else 0.0

    def compute_all(
        self,
        question: str,
        answer: str,
        reference: str,
        chunks: List[Dict],
        k: int = 5,
    ) -> Dict[str, float]:
        """Compute all semantic metrics at once."""
        t0 = time.time()
        result = {
            "semantic_answer_similarity": self.answer_similarity(answer, reference),
            "semantic_context_answer_sim": self.context_answer_similarity(
                answer, chunks
            ),
            "semantic_question_answer_sim": self.question_answer_similarity(
                question, answer
            ),
            "semantic_recall_at_k": self.semantic_recall_at_k(
                question, chunks, reference, k
            ),
            "semantic_precision_at_k": self.semantic_precision_at_k(
                chunks, reference, k
            ),
        }
        result["semantic_eval_latency_ms"] = (time.time() - t0) * 1000
        return result

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        return len(self._cache)
