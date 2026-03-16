"""
Advanced retrieval methods for RAG pipelines.

This module provides state-of-the-art retrieval techniques:
- HyDE (Hypothetical Document Embeddings)
- Multi-query retrieval
- Cross-encoder reranking
- Ensemble retrieval
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


# ======================================================================
# HyDE Retriever
# ======================================================================

class HydeRetriever(BaseComponent):
    """Hypothetical Document Embeddings (HyDE) retriever.

    HyDE improves retrieval by:
    1. Using an LLM to generate a *hypothetical* answer to the question
    2. Embedding the hypothetical answer instead of the question
    3. Retrieving chunks similar to the hypothetical answer

    This bridges the domain gap between query and document distributions.

    Reference: Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels"
    """

    def __init__(
        self,
        generator: Any,
        k: int = 5,
        use_hyde: bool = True,
        hyde_prompt: Optional[str] = None,
    ) -> None:
        """
        Args:
            generator: LLM generator to create hypothetical answers.
            k: Number of chunks to retrieve.
            use_hyde: Whether to use HyDE or standard retrieval.
            hyde_prompt: Prompt template for generating hypothetical answers.
                Must contain {question} placeholder.
        """
        self.generator = generator
        self.k = k
        self.use_hyde = use_hyde
        self.hyde_prompt = hyde_prompt or (
            "Please write a passage that answers the following question. "
            "Be specific and include relevant details. If you don't know, "
            "make an educated guess based on the question.\n\n"
            "Question: {question}\n\n"
            "Passage:"
        )

    @property
    def name(self) -> str:
        return "HydeRetriever"

    def get_params(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "use_hyde": self.use_hyde,
        }

    def set_params(self, **params: Any) -> None:
        if "k" in params:
            self.k = int(params["k"])
        if "use_hyde" in params:
            self.use_hyde = bool(params["use_hyde"])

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
        """Retrieve using HyDE or standard dense retrieval.

        Args:
            query_embedding: Query embedding shape (1, dim) or (dim,).
            index: Vector index with .query() method.
            metadata: Chunk metadata list.
            bm25: BM25 index (unused in HyDE).
            query_text: Original question text.
            k: Override k if provided.
            parent_store: Parent chunk store for expansion.

        Returns:
            Retrieved chunks with retrieval_score.
        """
        k = k or self.k

        if not self.use_hyde:
            # Fall back to standard dense retrieval
            return self._dense_retrieve(query_embedding, index, metadata, k, parent_store or {})

        # Generate hypothetical answer
        hypothetical = self._generate_hypothetical(query_text)
        logger.info("HyDE generated hypothetical answer: %s...", hypothetical[:100])

        # Embed the hypothetical answer
        hypo_embedding = self.generator._embed_single(hypothetical) if hasattr(self.generator, '_embed_single') else None
        
        # If we can't get embedding, fall back
        if hypo_embedding is None:
            logger.warning("HyDE: Could not generate embedding, falling back to dense retrieval")
            return self._dense_retrieve(query_embedding, index, metadata, k, parent_store or {})

        hypo_embedding = np.atleast_2d(np.array(hypo_embedding, dtype=np.float32))
        
        # Retrieve using hypothetical embedding
        labels, distances = index.query(hypo_embedding, k=k)
        labels, distances = labels[0], distances[0]

        results: List[Dict] = []
        scores: List[float] = []
        for idx, dist in zip(labels, distances):
            idx = int(idx)
            if 0 <= idx < len(metadata):
                results.append(metadata[idx])
                scores.append(float(dist))

        results = self._attach_scores(results, scores)
        results = self._expand_to_parents(results, parent_store or {})
        return results[:k]

    def _generate_hypothetical(self, question: str) -> str:
        """Generate a hypothetical answer passage."""
        prompt = self.hyde_prompt.format(question=question)
        
        # Try to use the generator
        try:
            if hasattr(self.generator, '__call__'):
                # OllamaGenerator style
                messages = [{"role": "user", "content": prompt}]
                return self.generator(messages)
            else:
                # Direct call
                return self.generator(prompt)
        except Exception as e:
            logger.warning("HyDE generation failed: %s", e)
            return question

    def _dense_retrieve(
        self,
        query_embedding: np.ndarray,
        index: Any,
        metadata: List[Dict],
        k: int,
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        """Standard dense retrieval fallback."""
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

        results = self._attach_scores(results, scores)
        results = self._expand_to_parents(results, parent_store)
        return results[:k]

    @staticmethod
    def _attach_scores(chunks: List[Dict], scores: List[float]) -> List[Dict]:
        """Attach retrieval_score to chunks."""
        result = []
        for chunk, score in zip(chunks, scores):
            c = dict(chunk)
            c["retrieval_score"] = float(score)
            result.append(c)
        return result

    @staticmethod
    def _expand_to_parents(
        chunks: List[Dict],
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        """Expand child chunks to parent text and deduplicate."""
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
                expanded.append(expanded_chunk)
            else:
                expanded.append(chunk)

        return expanded


# ======================================================================
# Multi-Query Retriever
# ======================================================================

class MultiQueryRetriever(BaseComponent):
    """Multi-query retrieval with LLM-generated query variations.

    Generates multiple paraphrased versions of the query, retrieves for each,
    and merges results with deduplication. This improves recall by capturing
    different semantic angles of the question.
    """

    def __init__(
        self,
        generator: Any,
        k: int = 5,
        num_queries: int = 3,
        deduplicate: bool = True,
    ) -> None:
        """
        Args:
            generator: LLM to generate query variations.
            k: Final number of chunks to return.
            num_queries: Number of query variations to generate.
            deduplicate: Whether to deduplicate by chunk_id.
        """
        self.generator = generator
        self.k = k
        self.num_queries = num_queries
        self.deduplicate = deduplicate

        self.variation_prompt = (
            "Generate {num} different versions of the following question. "
            "Each version should ask the same thing but with different wording.\n\n"
            "Question: {question}\n\n"
            "Variations (one per line):\n"
        )

    @property
    def name(self) -> str:
        return "MultiQueryRetriever"

    def get_params(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "num_queries": self.num_queries,
            "deduplicate": self.deduplicate,
        }

    def set_params(self, **params: Any) -> None:
        if "k" in params:
            self.k = int(params["k"])
        if "num_queries" in params:
            self.num_queries = int(params["num_queries"])
        if "deduplicate" in params:
            self.deduplicate = bool(params["deduplicate"])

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
        """Retrieve using multiple query variations.

        Args:
            query_embedding: Original query embedding.
            index: Vector index.
            metadata: Chunk metadata.
            bm25: BM25 index (unused).
            query_text: Original question.
            k: Override k if provided.
            parent_store: Parent store for expansion.

        Returns:
            Merged and deduplicated retrieved chunks.
        """
        k = k or self.k

        # Generate query variations
        variations = self._generate_variations(query_text)
        logger.info("MultiQuery generated %d variations: %s", len(variations), variations[:3])

        # Collect all results
        all_results: List[Dict] = []
        seen_ids: set = set()

        for variation in variations:
            # Embed variation
            try:
                var_embedding = self.generator._embed_single(variation) if hasattr(self.generator, '_embed_single') else None
                if var_embedding is None:
                    continue
                var_embedding = np.atleast_2d(np.array(var_embedding, dtype=np.float32))
                
                # Retrieve
                labels, distances = index.query(var_embedding, k=max(k, 10))
                labels, distances = labels[0], distances[0]

                for idx, dist in zip(labels, distances):
                    idx = int(idx)
                    if 0 <= idx < len(metadata):
                        chunk = metadata[idx].copy()
                        chunk["retrieval_score"] = float(dist)
                        chunk["source_query"] = variation
                        
                        chunk_id = chunk.get("chunk_id", str(idx))
                        if self.deduplicate:
                            if chunk_id not in seen_ids:
                                all_results.append(chunk)
                                seen_ids.add(chunk_id)
                        else:
                            all_results.append(chunk)
            except Exception as e:
                logger.warning("MultiQuery: Failed for variation '%s': %s", variation[:50], e)

        # Sort by score and take top-k
        all_results.sort(key=lambda x: x.get("retrieval_score", 0), reverse=True)
        results = all_results[:k]

        # Expand to parents
        results = HydeRetriever._expand_to_parents(results, parent_store or {})
        return results

    def _generate_variations(self, question: str) -> List[str]:
        """Generate paraphrased query variations."""
        prompt = self.variation_prompt.format(
            num=self.num_queries,
            question=question
        )

        try:
            if hasattr(self.generator, '__call__'):
                messages = [{"role": "user", "content": prompt}]
                response = self.generator(messages)
            else:
                response = self.generator(prompt)

            # Parse variations (one per line)
            variations = [line.strip() for line in response.strip().split('\n') if line.strip()]
            
            # Filter out the original question
            variations = [v for v in variations if v.lower() != question.lower()]
            
            # Ensure we have at least the original
            if not variations:
                variations = [question]
                
            return variations[:self.num_queries]
        except Exception as e:
            logger.warning("MultiQuery variation generation failed: %s", e)
            return [question] * self.num_queries


# ======================================================================
# Cross-Encoder Reranker
# ======================================================================

class CrossEncoderReranker(BaseComponent):
    """Rerank retrieved chunks using a cross-encoder.

    Cross-encoders process query and document together, providing more
    accurate relevance scores than bi-encoders (dense retrievers).

    Requires sentence-transformers CrossEncoder or similar.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 5,
    ) -> None:
        """
        Args:
            model_name: HuggingFace cross-encoder model.
            top_n: Number of chunks to return after reranking.
        """
        self.model_name = model_name
        self.top_n = top_n
        self._model = None

    @property
    def name(self) -> str:
        return "CrossEncoderReranker"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "top_n": self.top_n,
        }

    def set_params(self, **params: Any) -> None:
        if "model_name" in params:
            self.model_name = str(params["model_name"])
        if "top_n" in params:
            self.top_n = int(params["top_n"])

    def _load_model(self):
        """Lazy load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info("CrossEncoderReranker: loaded model '%s'", self.model_name)
            except ImportError:
                logger.warning(
                    "CrossEncoderReranker: sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
                raise
        return self._model

    def __call__(
        self,
        query: str,
        chunks: List[Dict],
    ) -> List[Dict]:
        """Rerank chunks by relevance to query.

        Args:
            query: The question/query string.
            chunks: Retrieved chunk dictionaries.

        Returns:
            Reranked chunks with updated retrieval_score.
        """
        if not chunks:
            return []

        try:
            model = self._load_model()
            
            # Prepare pairs
            pairs = [[query, chunk["text"]] for chunk in chunks]
            
            # Get scores
            scores = model.predict(pairs)
            
            # Attach scores
            for chunk, score in zip(chunks, scores):
                chunk["retrieval_score"] = float(score)
                chunk["reranker"] = "cross_encoder"
            
            # Sort and take top-n
            chunks.sort(key=lambda x: x.get("retrieval_score", 0), reverse=True)
            return chunks[:self.top_n]
            
        except Exception as e:
            logger.warning("CrossEncoderReranker failed: %s. Returning original chunks.", e)
            return chunks


# ======================================================================
# Ensemble Retriever
# ======================================================================

class EnsembleRetriever(BaseComponent):
    """Ensemble retrieval combining multiple retrievers with weighted fusion.

    Supports weighted combination of:
    - Dense retrieval (bi-encoder)
    - Sparse retrieval (BM25)
    - HyDE retrieval
    - Multi-query retrieval

    Uses weighted reciprocal rank fusion or score normalization.
    """

    def __init__(
        self,
        retrievers: List[Any],
        weights: Optional[List[float]] = None,
        k: int = 5,
        fusion: str = "rrf",
        rrf_k: int = 60,
    ) -> None:
        """
        Args:
            retrievers: List of retriever instances.
            weights: Weight for each retriever (default: equal).
            k: Final number of results.
            fusion: Fusion strategy - "rrf" or "normalized".
            rrf_k: RRF constant.
        """
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.k = k
        self.fusion = fusion
        self.rrf_k = rrf_k

    @property
    def name(self) -> str:
        return "EnsembleRetriever"

    def get_params(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "fusion": self.fusion,
            "num_retrievers": len(self.retrievers),
        }

    def set_params(self, **params: Any) -> None:
        if "k" in params:
            self.k = int(params["k"])
        if "fusion" in params:
            self.fusion = str(params["fusion"])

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
        """Retrieve using ensemble of retrievers.

        Args:
            query_embedding: Query embedding.
            index: Vector index.
            metadata: Chunk metadata.
            bm25: BM25 index.
            query_text: Query string.
            k: Override k if provided.
            parent_store: Parent store.

        Returns:
            Fused and ranked results.
        """
        k = k or self.k

        # Get results from each retriever
        all_rankings: List[List[Dict]] = []
        
        for retriever in self.retrievers:
            try:
                results = retriever(
                    query_embedding=query_embedding,
                    index=index,
                    metadata=metadata,
                    bm25=bm25,
                    query_text=query_text,
                    k=max(k, 10),
                    parent_store=parent_store,
                )
                all_rankings.append(results)
            except Exception as e:
                logger.warning("Ensemble: Retriever %s failed: %s", retriever.name, e)

        if not all_rankings:
            logger.warning("Ensemble: All retrievers failed")
            return []

        # Fuse results
        if self.fusion == "rrf":
            return self._reciprocal_rank_fusion(all_rankings, k, parent_store or {})
        else:
            return self._normalized_score_fusion(all_rankings, k, parent_store or {})

    def _reciprocal_rank_fusion(
        self,
        rankings: List[List[Dict]],
        k: int,
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        """Reciprocal Rank Fusion with weights."""
        rrf_scores: Dict[str, Dict] = {}  # chunk_id -> {chunk, score}

        for ranking, weight in zip(rankings, self.weights):
            for rank, chunk in enumerate(ranking):
                chunk_id = chunk.get("chunk_id", str(id(chunk)))
                
                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = {
                        "chunk": chunk.copy(),
                        "score": 0.0,
                    }
                
                rrf_scores[chunk_id]["score"] += weight / (self.rrf_k + rank)

        # Sort by fused score
        sorted_items = sorted(
            rrf_scores.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        results = []
        for item in sorted_items[:k]:
            chunk = item["chunk"]
            chunk["retrieval_score"] = item["score"]
            chunk["fusion"] = "rrf"
            results.append(chunk)

        return HydeRetriever._expand_to_parents(results, parent_store)

    def _normalized_score_fusion(
        self,
        rankings: List[List[Dict]],
        k: int,
        parent_store: Dict[str, str],
    ) -> List[Dict]:
        """Score normalization fusion."""
        # Normalize scores within each ranking
        normalized: List[List[Dict]] = []
        
        for ranking in rankings:
            if not ranking:
                continue
            
            scores = [c.get("retrieval_score", 0) for c in ranking]
            min_s, max_s = min(scores), max(scores)
            range_s = max_s - min_s if max_s > min_s else 1.0
            
            norm_ranking = []
            for chunk, score in zip(ranking, scores):
                chunk = chunk.copy()
                chunk["retrieval_score"] = (score - min_s) / range_s
                norm_ranking.append(chunk)
            
            normalized.append(norm_ranking)

        # Merge and average
        chunk_scores: Dict[str, Dict] = {}
        
        for norm_ranking, weight in zip(normalized, self.weights):
            for chunk in norm_ranking:
                chunk_id = chunk.get("chunk_id", str(id(chunk)))
                
                if chunk_id not in chunk_scores:
                    chunk_scores[chunk_id] = {
                        "chunk": chunk.copy(),
                        "score": 0.0,
                        "count": 0,
                    }
                
                chunk_scores[chunk_id]["score"] += weight * chunk.get("retrieval_score", 0)
                chunk_scores[chunk_id]["count"] += 1

        # Average scores
        results = []
        for item in chunk_scores.values():
            chunk = item["chunk"]
            chunk["retrieval_score"] = item["score"] / max(item["count"], 1)
            chunk["fusion"] = "normalized"
            results.append(chunk)

        results.sort(key=lambda x: x.get("retrieval_score", 0), reverse=True)
        return HydeRetriever._expand_to_parents(results[:k], parent_store)
