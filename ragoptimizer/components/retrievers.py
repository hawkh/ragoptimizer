from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


# ======================================================================
# Helpers
# ======================================================================

def _expand_to_parents(
    chunks: List[Dict],
    parent_store: Dict[str, str],
) -> List[Dict]:
    """Replace child text with parent text and deduplicate by parent_id.

    If the ``parent_store`` is empty or a chunk's ``parent_id`` is the
    same as its ``chunk_id``, the chunk is returned unchanged.
    """
    if not parent_store:
        return chunks

    seen_parents: set = set()
    expanded: List[Dict] = []

    for chunk in chunks:
        pid = chunk.get("parent_id", chunk["chunk_id"])
        if pid in seen_parents:
            continue
        seen_parents.add(pid)

        parent_text = parent_store.get(pid)
        if parent_text and parent_text != chunk["text"]:
            expanded_chunk = dict(chunk)
            expanded_chunk["text"] = parent_text
            expanded_chunk["parent_id"] = pid
            expanded.append(expanded_chunk)
        else:
            expanded.append(chunk)

    return expanded


def _attach_scores(
    chunks: List[Dict],
    scores: List[float],
) -> List[Dict]:
    """Attach ``retrieval_score`` to each chunk dict."""
    result = []
    for chunk, score in zip(chunks, scores):
        c = dict(chunk)
        c["retrieval_score"] = float(score)
        result.append(c)
    return result


# ======================================================================
# DenseRetriever
# ======================================================================

class DenseRetriever(BaseComponent):
    """Retrieve chunks using dense vector similarity only.

    Uses the vector index's ``.query()`` method to find the nearest
    neighbours of the query embedding.
    """

    def __init__(self, k: int = 5) -> None:
        self.k = k

    @property
    def name(self) -> str:
        return "DenseRetriever"

    def get_params(self) -> Dict[str, Any]:
        return {"k": self.k}

    def set_params(self, **params: Any) -> None:
        if "k" in params:
            self.k = int(params["k"])

    def __call__(
        self,
        query_embedding: np.ndarray,
        index: Any,
        metadata: List[Dict],
        bm25: Any = None,
        query_text: str = "",
        k: Optional[int] = None,
        parent_store: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        """Retrieve top-k chunks by dense similarity.

        Parameters
        ----------
        query_embedding:
            Shape ``(1, dim)`` or ``(dim,)`` query vector.
        index:
            Index object with ``.query(vectors, k)`` method.
        metadata:
            Chunk dicts (same order as index vectors).
        bm25:
            Ignored by this retriever.
        query_text:
            Ignored by this retriever.
        k:
            Override instance ``self.k`` if provided.
        parent_store:
            Maps parent_id to parent text for expansion.

        Returns
        -------
        list[dict]
            Retrieved chunks with ``retrieval_score``.
        """
        k = k or self.k
        q = np.atleast_2d(query_embedding).astype(np.float32)
        labels, distances = index.query(q, k=k)
        labels = labels[0]
        distances = distances[0]

        results: List[Dict] = []
        scores: List[float] = []
        for idx, dist in zip(labels, distances):
            idx = int(idx)
            if idx < 0 or idx >= len(metadata):
                continue
            results.append(metadata[idx])
            scores.append(float(dist))

        results = _attach_scores(results, scores)
        results = _expand_to_parents(results, parent_store or {})
        return results[:k]


# ======================================================================
# SparseRetriever
# ======================================================================

class SparseRetriever(BaseComponent):
    """Retrieve chunks using BM25 keyword matching only.

    Requires a pre-built ``rank_bm25.BM25Okapi`` instance and the
    corresponding metadata list.
    """

    def __init__(self, k: int = 5) -> None:
        self.k = k

    @property
    def name(self) -> str:
        return "SparseRetriever"

    def get_params(self) -> Dict[str, Any]:
        return {"k": self.k}

    def set_params(self, **params: Any) -> None:
        if "k" in params:
            self.k = int(params["k"])

    def __call__(
        self,
        query_embedding: np.ndarray,
        index: Any,
        metadata: List[Dict],
        bm25: Any = None,
        query_text: str = "",
        k: Optional[int] = None,
        parent_store: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        """Retrieve top-k chunks by BM25 score.

        Parameters
        ----------
        query_embedding:
            Ignored by this retriever.
        index:
            Ignored by this retriever.
        metadata:
            Chunk dicts (same order as BM25 corpus).
        bm25:
            A ``rank_bm25.BM25Okapi`` instance.
        query_text:
            The raw query string to tokenise for BM25.
        k:
            Override instance ``self.k`` if provided.
        parent_store:
            Maps parent_id to parent text for expansion.

        Returns
        -------
        list[dict]
            Retrieved chunks with ``retrieval_score``.
        """
        k = k or self.k

        if bm25 is None:
            logger.warning("SparseRetriever: BM25 index is None, returning empty")
            return []

        tokenized_query = query_text.lower().split()
        bm25_scores = bm25.get_scores(tokenized_query)
        top_indices = np.argsort(bm25_scores)[::-1][:k]

        results: List[Dict] = []
        scores: List[float] = []
        for idx in top_indices:
            idx = int(idx)
            if idx < 0 or idx >= len(metadata):
                continue
            results.append(metadata[idx])
            scores.append(float(bm25_scores[idx]))

        results = _attach_scores(results, scores)
        results = _expand_to_parents(results, parent_store or {})
        return results[:k]


# ======================================================================
# HybridRetriever
# ======================================================================

class HybridRetriever(BaseComponent):
    """Hybrid retriever combining dense and sparse search with RRF fusion.

    Supports three modes:

    - ``"hybrid"`` — reciprocal rank fusion of dense + BM25 results
    - ``"dense"`` — dense retrieval only
    - ``"sparse"`` — BM25 retrieval only

    Falls back to dense-only if ``bm25`` is ``None``.
    """

    def __init__(
        self,
        k: int = 5,
        k_dense: int = 10,
        k_sparse: int = 10,
        rrf_k: int = 60,
        mode: str = "hybrid",
    ) -> None:
        self.k = k
        self.k_dense = k_dense
        self.k_sparse = k_sparse
        self.rrf_k = rrf_k
        self.mode = mode

    @property
    def name(self) -> str:
        return "HybridRetriever"

    def get_params(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "k_dense": self.k_dense,
            "k_sparse": self.k_sparse,
            "rrf_k": self.rrf_k,
            "mode": self.mode,
        }

    def set_params(self, **params: Any) -> None:
        if "k" in params:
            self.k = int(params["k"])
        if "k_dense" in params:
            self.k_dense = int(params["k_dense"])
        if "k_sparse" in params:
            self.k_sparse = int(params["k_sparse"])
        if "rrf_k" in params:
            self.rrf_k = int(params["rrf_k"])
        if "mode" in params:
            self.mode = str(params["mode"])

    def __call__(
        self,
        query_embedding: np.ndarray,
        index: Any,
        metadata: List[Dict],
        bm25: Any = None,
        query_text: str = "",
        k: Optional[int] = None,
        parent_store: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        """Retrieve top-k chunks using the configured mode.

        Parameters
        ----------
        query_embedding:
            Shape ``(1, dim)`` or ``(dim,)`` query vector.
        index:
            Index object with ``.query(vectors, k)`` method.
        metadata:
            Chunk dicts (same order as index / BM25 corpus).
        bm25:
            A ``rank_bm25.BM25Okapi`` instance (or None).
        query_text:
            Raw query string for BM25 tokenisation.
        k:
            Override instance ``self.k`` if provided.
        parent_store:
            Maps parent_id to parent text for expansion.

        Returns
        -------
        list[dict]
            Retrieved chunks with ``retrieval_score``.
        """
        k = k or self.k
        effective_mode = self.mode

        # Fall back to dense if BM25 unavailable
        if bm25 is None and effective_mode in ("hybrid", "sparse"):
            logger.warning(
                "HybridRetriever: BM25 is None, falling back to dense-only"
            )
            effective_mode = "dense"

        if effective_mode == "dense":
            return self._dense_only(
                query_embedding, index, metadata, k, parent_store or {},
            )
        if effective_mode == "sparse":
            return self._sparse_only(
                metadata, bm25, query_text, k, parent_store or {},
            )

        # Hybrid mode — RRF fusion
        return self._hybrid(
            query_embedding, index, metadata, bm25, query_text, k,
            parent_store or {},
        )

    # ------------------------------------------------------------------
    # Internal strategies
    # ------------------------------------------------------------------

    def _dense_only(
        self,
        query_embedding: np.ndarray,
        index: Any,
        metadata: List[Dict],
        k: int,
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        q = np.atleast_2d(query_embedding).astype(np.float32)
        labels, distances = index.query(q, k=k)
        labels, distances = labels[0], distances[0]

        results: List[Dict] = []
        scores: List[float] = []
        for idx, dist in zip(labels, distances):
            idx = int(idx)
            if 0 <= idx < len(metadata):
                results.append(metadata[idx])
                scores.append(float(dist))

        results = _attach_scores(results, scores)
        results = _expand_to_parents(results, parent_store)
        return results[:k]

    def _sparse_only(
        self,
        metadata: List[Dict],
        bm25: Any,
        query_text: str,
        k: int,
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        tokenized = query_text.lower().split()
        bm25_scores = bm25.get_scores(tokenized)
        top_indices = np.argsort(bm25_scores)[::-1][:k]

        results: List[Dict] = []
        scores: List[float] = []
        for idx in top_indices:
            idx = int(idx)
            if 0 <= idx < len(metadata):
                results.append(metadata[idx])
                scores.append(float(bm25_scores[idx]))

        results = _attach_scores(results, scores)
        results = _expand_to_parents(results, parent_store)
        return results[:k]

    def _hybrid(
        self,
        query_embedding: np.ndarray,
        index: Any,
        metadata: List[Dict],
        bm25: Any,
        query_text: str,
        k: int,
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        """Reciprocal Rank Fusion of dense + sparse results."""
        # Dense retrieval
        q = np.atleast_2d(query_embedding).astype(np.float32)
        d_labels, _ = index.query(q, k=self.k_dense)
        d_labels = d_labels[0]

        # Sparse retrieval
        tokenized = query_text.lower().split()
        bm25_scores = bm25.get_scores(tokenized)
        s_indices = np.argsort(bm25_scores)[::-1][:self.k_sparse]

        # RRF scoring: score(doc) = sum(1 / (rrf_k + rank))
        rrf_scores: Dict[int, float] = {}

        for rank, idx in enumerate(d_labels):
            idx = int(idx)
            if 0 <= idx < len(metadata):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, idx in enumerate(s_indices):
            idx = int(idx)
            if 0 <= idx < len(metadata):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        # Sort by fused score descending
        sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

        results: List[Dict] = []
        scores: List[float] = []
        for idx in sorted_indices[:k]:
            results.append(metadata[idx])
            scores.append(rrf_scores[idx])

        results = _attach_scores(results, scores)
        results = _expand_to_parents(results, parent_store)
        return results[:k]
