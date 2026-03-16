from __future__ import annotations

import logging
from typing import Any, Dict, List

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


class IdentityReranker(BaseComponent):
    """Pass-through reranker that optionally truncates results.

    When ``enabled`` is ``False`` (the default), chunks are returned
    unchanged except for slicing to ``top_n``.  This serves as a
    no-op placeholder in pipelines that may later swap in a
    cross-encoder reranker.
    """

    def __init__(self, enabled: bool = False, top_n: int = 5) -> None:
        self.enabled = enabled
        self.top_n = top_n

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "IdentityReranker"

    def get_params(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "top_n": self.top_n}

    def set_params(self, **params: Any) -> None:
        if "enabled" in params:
            self.enabled = bool(params["enabled"])
        if "top_n" in params:
            self.top_n = int(params["top_n"])

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def __call__(self, query: str, chunks: List[Dict]) -> List[Dict]:
        """Rerank (or pass through) retrieved chunks.

        When ``enabled`` is ``False``, chunks are returned unchanged
        (sliced to ``top_n``).  When ``enabled`` is ``True``, a simple
        keyword-overlap relevance score is computed for each chunk and
        they are sorted by descending score before slicing.

        Parameters
        ----------
        query:
            The user's question.
        chunks:
            Candidate chunks from the retriever.

        Returns
        -------
        list[dict]
            Top ``top_n`` chunks, re-scored if ``enabled`` is ``True``.

        Note
        ----
        For production-quality reranking, add a ``CrossEncoderReranker``
        class that uses a dedicated cross-encoder model (e.g.
        ``cross-encoder/ms-marco-MiniLM-L-6-v2``) as a separate
        component.
        """
        if not chunks:
            return chunks

        if not self.enabled:
            return chunks[: self.top_n]

        # Simple keyword-overlap reranking (pure Python, no model needed)
        query_words = set(query.lower().split())
        scored = []
        for chunk in chunks:
            text_words = set(chunk.get("text", "").lower().split())
            overlap = len(query_words & text_words)
            total = len(query_words) if query_words else 1
            score = overlap / total
            scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_n = self.top_n
        return [chunk for _, chunk in scored[:top_n]]
