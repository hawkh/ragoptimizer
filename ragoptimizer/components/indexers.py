from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


# ======================================================================
# Index wrapper classes — uniform .query() interface
# ======================================================================

class HNSWIndex:
    """Thin wrapper around an hnswlib index with a ``.query()`` method."""

    def __init__(self, index: Any) -> None:
        self._index = index

    def query(
        self, q_vectors: np.ndarray, k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search the HNSW index.

        Parameters
        ----------
        q_vectors:
            Query vectors of shape ``(n_queries, dim)``.
        k:
            Number of nearest neighbours to return.

        Returns
        -------
        (labels, distances)
            Both arrays have shape ``(n_queries, k)``.
        """
        # hnswlib returns (labels, distances)
        labels, distances = self._index.knn_query(q_vectors, k=k)
        return labels.astype(np.int64), distances.astype(np.float32)


class FAISSIndex:
    """Thin wrapper around a FAISS index with a ``.query()`` method."""

    def __init__(self, index: Any) -> None:
        self._index = index

    def query(
        self, q_vectors: np.ndarray, k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search the FAISS index.

        Parameters
        ----------
        q_vectors:
            Query vectors of shape ``(n_queries, dim)``, float32.
        k:
            Number of nearest neighbours to return.

        Returns
        -------
        (indices, scores)
            Both arrays have shape ``(n_queries, k)``.  Scores are
            inner-product similarities (higher is better).
        """
        q = np.ascontiguousarray(q_vectors, dtype=np.float32)
        scores, indices = self._index.search(q, k)
        return indices.astype(np.int64), scores.astype(np.float32)


# ======================================================================
# HNSWIndexer
# ======================================================================

class HNSWIndexer(BaseComponent):
    """Build an HNSW index using *hnswlib*.

    Parameters
    ----------
    hnsw_m : int
        Number of bi-directional links per element (default 16).
    hnsw_ef_construct : int
        Size of the dynamic candidate list during construction (200).
    hnsw_ef_search : int
        Size of the dynamic candidate list during search (50).
    space : str
        Distance metric — ``"cosine"`` or ``"l2"`` (default ``"cosine"``).
    """

    def __init__(
        self,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 200,
        hnsw_ef_search: int = 50,
        space: str = "cosine",
    ) -> None:
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construct = hnsw_ef_construct
        self.hnsw_ef_search = hnsw_ef_search
        self.space = space

    @property
    def name(self) -> str:
        return "HNSWIndexer"

    def get_params(self) -> Dict[str, Any]:
        return {
            "hnsw_m": self.hnsw_m,
            "hnsw_ef_construct": self.hnsw_ef_construct,
            "hnsw_ef_search": self.hnsw_ef_search,
            "space": self.space,
        }

    def set_params(self, **params: Any) -> None:
        if "hnsw_m" in params:
            self.hnsw_m = int(params["hnsw_m"])
        if "hnsw_ef_construct" in params:
            self.hnsw_ef_construct = int(params["hnsw_ef_construct"])
        if "hnsw_ef_search" in params:
            self.hnsw_ef_search = int(params["hnsw_ef_search"])
        if "space" in params:
            self.space = str(params["space"])

    def __call__(self, embeddings: np.ndarray) -> HNSWIndex:
        """Build and return an HNSW index from the given embeddings.

        Parameters
        ----------
        embeddings:
            Float32 array of shape ``(n, dim)``.

        Returns
        -------
        HNSWIndex
            Wrapper with a ``.query(q_vectors, k)`` method.
        """
        try:
            import hnswlib  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "hnswlib is required for HNSWIndexer. "
                "Install it with: pip install hnswlib"
            )

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        n, dim = embeddings.shape
        logger.info(
            "HNSWIndexer: building index — n=%d, dim=%d, M=%d, ef_construct=%d",
            n, dim, self.hnsw_m, self.hnsw_ef_construct,
        )

        index = hnswlib.Index(space=self.space, dim=dim)
        index.init_index(
            max_elements=n,
            M=self.hnsw_m,
            ef_construction=self.hnsw_ef_construct,
        )
        index.add_items(embeddings, ids=np.arange(n))
        index.set_ef(self.hnsw_ef_search)

        logger.info("HNSWIndexer: index built successfully")
        logger.info("Index built: %d vectors, dim=%d", n, dim)
        return HNSWIndex(index)


# ======================================================================
# FAISSIndexer
# ======================================================================

class FAISSIndexer(BaseComponent):
    """Build a flat inner-product FAISS index.

    Uses ``faiss.IndexFlatIP`` — exact search, no tunable parameters.
    Expects L2-normalised input vectors so that inner product equals
    cosine similarity.
    """

    @property
    def name(self) -> str:
        return "FAISSIndexer"

    def get_params(self) -> Dict[str, Any]:
        return {}

    def set_params(self, **params: Any) -> None:
        pass

    def __call__(self, embeddings: np.ndarray) -> FAISSIndex:
        """Build and return a FAISS flat-IP index.

        Parameters
        ----------
        embeddings:
            Float32 array of shape ``(n, dim)``.

        Returns
        -------
        FAISSIndex
            Wrapper with a ``.query(q_vectors, k)`` method.
        """
        try:
            import faiss  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "faiss-cpu is required for FAISSIndexer. "
                "Install it with: pip install faiss-cpu"
            )

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        n, dim = embeddings.shape
        logger.info("FAISSIndexer: building IndexFlatIP — n=%d, dim=%d", n, dim)

        index = faiss.IndexFlatIP(dim)
        index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

        logger.info("FAISSIndexer: index built successfully")
        logger.info("Index built: %d vectors, dim=%d", n, dim)
        return FAISSIndex(index)
