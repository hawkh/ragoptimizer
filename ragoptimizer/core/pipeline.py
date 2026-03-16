from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..cache.stage_cache import StageCache

logger = logging.getLogger("ragoptimizer.pipeline")


class RAGPipeline:
    """
    Assembles RAG components and executes a single parameter configuration.

    The pipeline stages (in order):
        parse -> chunk -> embed -> index -> (BM25 build) -> retrieve -> rerank -> prompt -> generate

    The pipeline uses a :class:`~ragoptimizer.cache.stage_cache.StageCache` to
    avoid recomputing expensive stages when only downstream parameters change.
    For example, if only ``retriever.k`` changes between two trials the cached
    parse/chunk/embed results are reused automatically.

    Attributes:
        parser: Extracts raw elements from PDF files.
        chunker: Splits elements into retrieval-ready chunks (plus an optional
            parent store for parent-child strategies).
        embedder: Produces dense vector embeddings from text.
        indexer: Builds an approximate nearest-neighbour index over embeddings.
        retriever: Fetches candidate chunks given a query.
        reranker: Re-scores and reorders retrieved chunks.
        prompt: Formats a question and context chunks into LLM messages.
        generator: Calls an LLM to produce the final answer.
        cache: Disk-backed stage cache shared across trials.
    """

    # Stage dependency order -- a change at stage N invalidates N+1 through end
    STAGE_ORDER: List[str] = [
        "parse", "chunk", "embed", "index",
        "retrieve", "rerank", "prompt", "generate",
    ]

    def __init__(
        self,
        parser: Any,       # BaseComponent -- pdf_paths -> elements
        chunker: Any,      # BaseComponent -- elements -> (chunks, parent_store)
        embedder: Any,     # BaseComponent -- texts -> np.ndarray
        indexer: Any,      # BaseComponent -- embeddings -> index
        retriever: Any,    # BaseComponent -- (query, index, ...) -> chunks
        reranker: Any,     # BaseComponent -- (query, chunks) -> chunks
        prompt: Any,       # BaseComponent -- (question, chunks) -> messages
        generator: Any,    # BaseComponent -- messages -> answer
        cache: Optional[StageCache] = None,
    ) -> None:
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.indexer = indexer
        self.retriever = retriever
        self.reranker = reranker
        self.prompt = prompt
        self.generator = generator
        self.cache = cache or StageCache()

        # Cached intermediate results (within this pipeline instance)
        self._elements: Optional[List[Any]] = None
        self._chunks: Optional[List[Dict[str, Any]]] = None
        self._parent_store: Optional[Dict[str, Any]] = None
        self._embeddings: Optional[np.ndarray] = None
        self._index: Any = None
        self._metadata: Optional[List[Dict[str, Any]]] = None
        self._bm25: Any = None

    # ------------------------------------------------------------------
    # Parameter application
    # ------------------------------------------------------------------

    def set_params(self, params: Dict[str, Any]) -> None:
        """Apply a flat param dict to the appropriate components.

        Keys use dotted notation: ``"chunker.chunk_size"`` routes the value to
        ``self.chunker.set_params(chunk_size=...)``.

        Args:
            params: Flat dictionary mapping ``"component.param_name"`` strings
                to concrete values.
        """
        # Group params by component
        component_params: Dict[str, Dict[str, Any]] = {}
        for key, value in params.items():
            parts = key.split(".", 1)
            if len(parts) == 2:
                component_name, param_name = parts
                component_params.setdefault(component_name, {})[param_name] = value
            else:
                logger.warning("Param key '%s' has no component prefix -- skipping", key)

        # Apply to each component
        component_map: Dict[str, Any] = {
            "parser": self.parser,
            "chunker": self.chunker,
            "embedder": self.embedder,
            "indexer": self.indexer,
            "retriever": self.retriever,
            "reranker": self.reranker,
            "prompt": self.prompt,
            "generator": self.generator,
        }

        for comp_name, comp_params in component_params.items():
            comp = component_map.get(comp_name)
            if comp is None:
                logger.warning(
                    "Unknown component '%s' -- skipping params: %s",
                    comp_name,
                    comp_params,
                )
                continue
            comp.set_params(**comp_params)

    def get_all_params(self) -> Dict[str, Any]:
        """Return a flat dict of every component's current params.

        Returns:
            Dictionary with dotted keys, e.g. ``{"chunker.chunk_size": 512}``.
        """
        result: Dict[str, Any] = {}
        for comp_name, comp in self._component_map().items():
            for k, v in comp.get_params().items():
                result[f"{comp_name}.{k}"] = v
        return result

    # ------------------------------------------------------------------
    # Ingestion pipeline
    # ------------------------------------------------------------------

    def ingest(self, pdf_paths: List[str]) -> Dict[str, float]:
        """Run the ingestion pipeline: parse -> chunk -> embed -> index -> BM25.

        Uses the stage cache to skip unchanged stages.  For example, if the
        chunker parameters haven't changed and the parsed elements are
        identical, the chunk stage is skipped entirely.

        Args:
            pdf_paths: List of filesystem paths to PDF documents.

        Returns:
            Timing dict mapping stage names to elapsed milliseconds.  Stages
            served from cache are omitted (their cost is ~0).

        Raises:
            FileNotFoundError: If any of the provided PDF paths do not exist.
            RuntimeError: If parsing produces zero elements.
        """
        if not pdf_paths:
            raise ValueError("pdf_paths must be a non-empty list")

        # Reset stale state from previous trials to prevent cross-contamination
        self._bm25 = None
        self._elements = None
        self._chunks = None
        self._parent_store = None
        self._embeddings = None
        self._index = None
        self._metadata = None

        timing: Dict[str, float] = {}

        # Hash inputs for cache keys
        input_hash = self.cache.hash_content(sorted(pdf_paths))

        # -- Stage 1: Parse -------------------------------------------------
        parse_key = self.parser.param_hash()
        cached = self.cache.get("parse", parse_key, input_hash)
        if cached is not None:
            self._elements = cached
            logger.info("Parse: cached (%d elements)", len(self._elements))
        else:
            t0 = time.perf_counter()
            self._elements = self.parser(pdf_paths)
            timing["parse_ms"] = (time.perf_counter() - t0) * 1000
            self.cache.put("parse", parse_key, input_hash, self._elements)
            logger.info(
                "Parse: %d elements in %.0fms",
                len(self._elements),
                timing["parse_ms"],
            )

        if not self._elements:
            raise RuntimeError(
                "Parsing produced zero elements -- check PDF paths and parser config"
            )

        # -- Stage 2: Chunk --------------------------------------------------
        elements_hash = self.cache.hash_content(self._elements)
        chunk_key = self.chunker.param_hash()
        cached = self.cache.get("chunk", chunk_key, elements_hash)
        if cached is not None:
            self._chunks, self._parent_store = cached
            logger.info("Chunk: cached (%d chunks)", len(self._chunks))
        else:
            t0 = time.perf_counter()
            self._chunks, self._parent_store = self.chunker(self._elements)
            timing["chunk_ms"] = (time.perf_counter() - t0) * 1000
            self.cache.put(
                "chunk", chunk_key, elements_hash,
                (self._chunks, self._parent_store),
            )
            logger.info(
                "Chunk: %d chunks in %.0fms",
                len(self._chunks),
                timing["chunk_ms"],
            )

        if not self._chunks:
            raise RuntimeError(
                "Chunking produced zero chunks -- check chunker config"
            )

        # -- Stage 3: Embed --------------------------------------------------
        texts = [c["text"] for c in self._chunks]
        texts_hash = self.cache.hash_content(texts)
        embed_key = self.embedder.param_hash()
        cached = self.cache.get("embed", embed_key, texts_hash)
        if cached is not None:
            self._embeddings = cached
            logger.info("Embed: cached (%s)", self._embeddings.shape)
        else:
            t0 = time.perf_counter()
            self._embeddings = self.embedder(texts)
            timing["embed_ms"] = (time.perf_counter() - t0) * 1000
            self.cache.put("embed", embed_key, texts_hash, self._embeddings)
            logger.info(
                "Embed: %s in %.0fms",
                self._embeddings.shape,
                timing["embed_ms"],
            )

        # Dimension mismatch detection
        if hasattr(self, '_last_embed_dim') and self._last_embed_dim != self._embeddings.shape[1]:
            logger.warning(f"Embedding dimension changed: {self._last_embed_dim} -> {self._embeddings.shape[1]}")
        self._last_embed_dim = self._embeddings.shape[1]

        # -- Stage 4: Index --------------------------------------------------
        # Index objects are often C-level (hnswlib, FAISS) and not safely
        # serialisable, so we always rebuild them.
        t0 = time.perf_counter()
        self._index = self.indexer(self._embeddings)
        timing["index_ms"] = (time.perf_counter() - t0) * 1000
        logger.info("Index: built in %.0fms", timing["index_ms"])

        # -- Stage 5: Build BM25 (optional) ----------------------------------
        t0 = time.perf_counter()
        try:
            from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

            tokenized = [c["text"].lower().split() for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized)
            timing["bm25_ms"] = (time.perf_counter() - t0) * 1000
            logger.info("BM25: ready in %.0fms", timing["bm25_ms"])
        except ImportError:
            logger.info("rank_bm25 not installed -- sparse retrieval disabled")
            self._bm25 = None
        except Exception as exc:
            logger.warning("BM25 build failed: %s -- sparse retrieval disabled", exc)
            self._bm25 = None

        # Save metadata reference (chunks carry page/section info for metrics)
        self._metadata = self._chunks

        return timing

    # ------------------------------------------------------------------
    # Query pipeline
    # ------------------------------------------------------------------

    def query(self, question: str) -> Tuple[str, List[Dict[str, Any]], Dict[str, float]]:
        """Run a single query through the full retrieval-generation pipeline.

        Args:
            question: The natural-language question to answer.

        Returns:
            A 3-tuple of ``(answer, retrieved_chunks, timing)`` where:

            * **answer** -- The LLM-generated response string.
            * **retrieved_chunks** -- The list of chunk dicts that were used
              as context (after retrieval and reranking).
            * **timing** -- Stage-level latency breakdown in milliseconds,
              including a ``total_ms`` entry.

        Raises:
            RuntimeError: If :meth:`ingest` has not been called yet.
        """
        if self._index is None:
            raise RuntimeError("Pipeline not ingested. Call ingest() first.")

        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        if not self._chunks:
            logger.warning("query() called but no chunks available — returning empty answer")
            return "", [], {"total_ms": 0.0}

        timing: Dict[str, float] = {}

        # -- Retrieve --------------------------------------------------------
        t0 = time.perf_counter()
        q_embedding = self.embedder([question])

        # Build kwargs for retriever -- components inspect only what they need
        retrieve_kwargs: Dict[str, Any] = {
            "query_embedding": q_embedding,
            "index": self._index,
            "metadata": self._metadata,
            "parent_store": self._parent_store,
            "query_text": question,
        }

        # Only pass BM25 if available
        if self._bm25 is not None:
            retrieve_kwargs["bm25"] = self._bm25

        chunks: List[Dict[str, Any]] = self.retriever(**retrieve_kwargs)
        timing["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        # -- Rerank ----------------------------------------------------------
        t0 = time.perf_counter()
        chunks = self.reranker(question, chunks)
        timing["rerank_ms"] = (time.perf_counter() - t0) * 1000

        # -- Prompt ----------------------------------------------------------
        t0 = time.perf_counter()
        messages = self.prompt(question, chunks)
        timing["prompt_ms"] = (time.perf_counter() - t0) * 1000

        # -- Generate --------------------------------------------------------
        t0 = time.perf_counter()
        answer: str = self.generator(messages)
        timing["generate_ms"] = (time.perf_counter() - t0) * 1000

        timing["total_ms"] = sum(timing.values())

        return answer, chunks, timing

    # ------------------------------------------------------------------
    # Batch query
    # ------------------------------------------------------------------

    def query_batch(
        self,
        questions: List[str],
    ) -> List[Tuple[str, List[Dict[str, Any]], Dict[str, float]]]:
        """Run multiple queries sequentially and return all results.

        Convenience wrapper around :meth:`query` that collects results into a
        list while gracefully handling per-question failures.

        Args:
            questions: List of natural-language questions.

        Returns:
            A list of ``(answer, chunks, timing)`` tuples, one per question.
            On failure for a given question the tuple is
            ``("", [], {"error": ...})``.
        """
        results: List[Tuple[str, List[Dict[str, Any]], Dict[str, float]]] = []
        for q in questions:
            try:
                results.append(self.query(q))
            except Exception as exc:
                logger.error("query_batch error on '%s': %s", q[:60], exc)
                results.append(("", [], {"error": str(exc)}))
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _component_map(self) -> Dict[str, Any]:
        """Return name -> component mapping."""
        return {
            "parser": self.parser,
            "chunker": self.chunker,
            "embedder": self.embedder,
            "indexer": self.indexer,
            "retriever": self.retriever,
            "reranker": self.reranker,
            "prompt": self.prompt,
            "generator": self.generator,
        }

    @property
    def is_ingested(self) -> bool:
        """Whether :meth:`ingest` has been called successfully."""
        return self._index is not None

    @property
    def n_chunks(self) -> int:
        """Number of chunks currently stored, or 0 if not ingested."""
        return len(self._chunks) if self._chunks else 0

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the stored embeddings, or 0 if not ingested."""
        if self._embeddings is not None:
            return int(self._embeddings.shape[1])
        return 0

    def reset(self) -> None:
        """Clear all cached intermediate results within this instance.

        Does **not** clear the shared :class:`StageCache` on disk.
        """
        self._elements = None
        self._chunks = None
        self._parent_store = None
        self._embeddings = None
        self._index = None
        self._metadata = None
        self._bm25 = None

    def __repr__(self) -> str:
        status = "ingested" if self.is_ingested else "not ingested"
        return (
            f"RAGPipeline(status={status}, chunks={self.n_chunks}, "
            f"embed_dim={self.embedding_dim})"
        )
