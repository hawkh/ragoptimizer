from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .components import (
    PDFPlumberParser,
    ParentChildChunker,
    OllamaEmbedder,
    HNSWIndexer,
    HybridRetriever,
    IdentityReranker,
    PromptTemplate,
    OllamaGenerator,
)
from .core.pipeline import RAGPipeline
from .core.trial import Trial
from .search.base import BaseSearch
from .cache.stage_cache import StageCache
from .evaluation.metrics import compute_all_metrics
from .evaluation.dataset import QADataset, QAPair
from .evaluation.evaluator import Evaluator
from .results.results import SearchResults

logger = logging.getLogger("ragoptimizer")


class RAGOptimizer:
    """Top-level optimizer: searches RAG hyperparameter space.

    Orchestrates the full search loop -- for every parameter combination
    proposed by the search strategy it builds a pipeline, ingests the
    provided PDFs, evaluates all QA pairs, and records the metrics.  Stage
    caching ensures that expensive steps (parsing, embedding) are not
    repeated when only downstream knobs change.

    Usage::

        optimizer = RAGOptimizer(
            pdf_paths=["textbook.pdf"],
            search=GridSearch(space),
            metric="recall_at_k",
        )
        results = optimizer.fit(train_dataset)
        print(results.best_params_)
        final = optimizer.score(val_dataset)

    Attributes:
        pdf_paths: Filesystem paths to the PDF corpus.
        search: A :class:`~ragoptimizer.search.base.BaseSearch` strategy
            (grid, random, or Bayesian).
        metric: Name of the primary metric to optimise.
        k: The *k* used by recall@k and MRR@k.
        cache: Shared stage cache instance.
        ollama_base: Base URL for the Ollama API server.
    """

    # Metrics that can be optimised
    AVAILABLE_METRICS: set[str] = {
        # Tier 1 — Deterministic
        "recall_at_k", "mrr_at_k", "rouge1_f1", "rouge2_f1", "rougeL_f1",
        "back_reference", "context_relevance", "precision_at_k",
        "ndcg_at_k", "map_at_k", "token_f1", "exact_match",
        "answer_completeness", "answer_conciseness",
        # Tier 2 — Semantic
        "semantic_answer_similarity", "semantic_recall_at_k",
        "semantic_precision_at_k", "semantic_context_answer_sim",
        # Tier 3 — LLM-as-Judge
        "faithfulness", "answer_relevancy", "answer_correctness",
        "context_utilization",
    }

    # Tier membership for auto-detection
    TIER_1_METRICS: set[str] = {
        "recall_at_k", "mrr_at_k", "rouge1_f1", "rouge2_f1", "rougeL_f1",
        "back_reference", "context_relevance", "precision_at_k",
        "ndcg_at_k", "map_at_k", "token_f1", "exact_match",
        "answer_completeness", "answer_conciseness",
    }
    TIER_2_METRICS: set[str] = {
        "semantic_answer_similarity", "semantic_recall_at_k",
        "semantic_precision_at_k", "semantic_context_answer_sim",
    }
    TIER_3_METRICS: set[str] = {
        "faithfulness", "answer_relevancy", "answer_correctness",
        "context_utilization",
    }

    def __init__(
        self,
        pdf_paths: List[str],
        search: BaseSearch,
        metric: str = "recall_at_k",
        k: int = 5,
        cache_dir: str = ".ragopt_cache",
        ollama_base: str = "http://localhost:11434",
        eval_tiers: Optional[List[int]] = None,
    ) -> None:
        if metric not in self.AVAILABLE_METRICS:
            raise ValueError(
                f"Unknown metric '{metric}'. Available: {sorted(self.AVAILABLE_METRICS)}"
            )
        if not pdf_paths:
            raise ValueError("pdf_paths must be a non-empty list")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        if not ollama_base.startswith(("http://", "https://")):
            raise ValueError(f"ollama_base must be an HTTP URL, got: {ollama_base}")

        self.pdf_paths = pdf_paths
        self.search = search
        self.metric = metric
        self.k = k
        self.cache = StageCache(cache_dir)
        self.ollama_base = ollama_base

        # Auto-detect required tiers from the metric being optimized
        if eval_tiers is not None:
            self.eval_tiers = eval_tiers
        else:
            self.eval_tiers = self._detect_tiers(metric)

        # Create the evaluator
        self._evaluator = Evaluator(
            model="llama3.2:3b",
            embed_model="nomic-embed-text",
            base_url=ollama_base,
            k=k,
        )

        # Validate space
        try:
            n_trials = search.total_trials()
            if n_trials == 0:
                logger.warning("Search space produces 0 trials -- check your parameter definitions")
        except Exception:
            pass  # Some strategies (Bayesian) may not know count upfront

        # State
        self._results: Optional[SearchResults] = None
        self._best_pipeline: Optional[RAGPipeline] = None
        self._trials: List[Trial] = []

    def _detect_tiers(self, metric: str) -> List[int]:
        """Auto-detect which evaluation tiers are needed for the given metric."""
        tiers = [1]  # always run tier 1
        if metric in self.TIER_2_METRICS:
            tiers.append(2)
        if metric in self.TIER_3_METRICS:
            tiers.append(3)
        return tiers

    # ------------------------------------------------------------------
    # Pipeline factory
    # ------------------------------------------------------------------

    def _create_pipeline(self, params: dict = None) -> RAGPipeline:
        """Create a pipeline with components selected based on params.

        Component selection is driven by dotted parameter keys:

        - ``parser.type`` — ``"pdfplumber"`` (default) or ``"docling"``
        - ``chunker.strategy`` — ``"parent_child"`` (default), ``"fixed"``,
          or ``"sentence"``
        - ``indexer.type`` — ``"hnsw"`` (default) or ``"faiss_flat"``

        Args:
            params: Trial parameter dict.  Component-selection keys are
                consumed here; the remaining knobs are forwarded later
                via :pymethod:`RAGPipeline.set_params`.

        Returns:
            A new :class:`RAGPipeline` whose components match the requested
            types and share the optimizer's stage cache.
        """
        params = params or {}

        # Select parser
        parser_type = params.get("parser.type", "pdfplumber")
        if parser_type == "docling":
            from .components import DoclingParser
            parser = DoclingParser()
        else:
            parser = PDFPlumberParser()

        # Select chunker
        chunker_strategy = params.get("chunker.strategy", "parent_child")
        if chunker_strategy == "fixed":
            from .components import FixedChunker
            chunker = FixedChunker()
        elif chunker_strategy == "sentence":
            from .components import SentenceChunker
            chunker = SentenceChunker()
        else:
            chunker = ParentChildChunker()

        # Select indexer
        indexer_type = params.get("indexer.type", "hnsw")
        if indexer_type == "faiss_flat":
            from .components import FAISSIndexer
            indexer = FAISSIndexer()
        else:
            indexer = HNSWIndexer()

        return RAGPipeline(
            parser=parser,
            chunker=chunker,
            embedder=OllamaEmbedder(base_url=self.ollama_base),
            indexer=indexer,
            retriever=HybridRetriever(),
            reranker=IdentityReranker(),
            prompt=PromptTemplate(),
            generator=OllamaGenerator(base_url=self.ollama_base),
            cache=self.cache,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate_trial(
        self,
        pipeline: RAGPipeline,
        dataset: QADataset,
    ) -> Dict[str, float]:
        """Evaluate a pipeline on every QA pair using the full Evaluator.

        Runs whichever tiers are needed (auto-detected from the target
        metric, or explicitly set via ``eval_tiers``).

        Args:
            pipeline: An ingested :class:`RAGPipeline`.
            dataset: The QA evaluation dataset.

        Returns:
            Dictionary mapping metric names to their mean values across
            all pairs, plus ``avg_latency_ms``.
        """
        if len(dataset) == 0:
            logger.warning("Evaluation called with empty dataset -- returning zeros")
            return {m: 0.0 for m in self.AVAILABLE_METRICS}

        report = self._evaluator.evaluate(
            pipeline=pipeline,
            dataset=dataset,
            tiers=self.eval_tiers,
            verbose=False,
        )

        # Extract mean values from the report summaries
        metrics: Dict[str, float] = {}
        for name, summary in report.summaries.items():
            metrics[name] = summary.mean

        # Add latency
        latencies = [qr.latency_ms for qr in report.question_results if qr.latency_ms > 0]
        metrics["avg_latency_ms"] = float(np.mean(latencies)) if latencies else 0.0

        return metrics

    # ------------------------------------------------------------------
    # Fit (search loop)
    # ------------------------------------------------------------------

    def fit(self, dataset: QADataset, verbose: bool = True) -> SearchResults:
        """Run hyperparameter search on the training dataset.

        For each trial proposed by the search strategy:

        1. Create a pipeline with default components.
        2. Apply the trial's parameter configuration.
        3. Ingest the PDF corpus (cached stages are reused).
        4. Evaluate every QA pair and compute metrics.
        5. Record the trial result.

        Args:
            dataset: Training QA pairs used to score each trial.
            verbose: If ``True``, show a progress bar and print a summary
                when the search completes.

        Returns:
            A :class:`~ragoptimizer.results.results.SearchResults` instance
            containing the best parameters, all trial histories, and
            utilities for analysis and export.

        Raises:
            ValueError: If the dataset is empty.
        """
        if len(dataset) == 0:
            raise ValueError("Cannot fit on an empty dataset")

        total_start = time.time()
        n_trials = self.search.total_trials()

        if verbose:
            logger.info(
                "Starting search: %d trials, metric=%s, k=%d",
                n_trials,
                self.metric,
                self.k,
            )
            logger.info("Dataset: %d QA pairs", len(dataset))
            logger.info("PDFs: %s", self.pdf_paths)

        self._trials = []
        best_score: float = -1.0
        best_trial_id: int = 0
        best_params: Dict[str, Any] = {}

        # Use tqdm for progress if available; fall back to a plain iterator
        trial_iter = self.search.generate_trials()
        try:
            from tqdm import tqdm  # type: ignore[import-untyped]

            pbar: Any = tqdm(
                trial_iter, total=n_trials, desc="Trials", disable=not verbose,
            )
        except ImportError:
            pbar = trial_iter
            logger.info("tqdm not installed -- progress bar disabled")

        for trial_id, params in enumerate(pbar):
            trial = Trial(trial_id=trial_id, params=params)
            trial.start()

            try:
                # Create and configure pipeline
                pipeline = self._create_pipeline(params)
                pipeline.set_params(params)

                # Ingest (cached stages will be reused)
                ingest_timing = pipeline.ingest(self.pdf_paths)

                # Evaluate
                metrics = self._evaluate_trial(pipeline, dataset)
                trial.complete(metrics=metrics, timing=ingest_timing)

                # Report to search strategy (important for Bayesian)
                self.search.report_result(trial_id, metrics)

                # Track best
                score = metrics.get(self.metric, 0.0)
                if score > best_score:
                    best_score = score
                    best_trial_id = trial_id
                    best_params = params.copy()
                    self._best_pipeline = pipeline

                if hasattr(pbar, "set_postfix"):
                    pbar.set_postfix(
                        {self.metric: f"{score:.4f}", "best": f"{best_score:.4f}"},
                    )

            except Exception as exc:
                trial.fail(str(exc))
                logger.error("Trial %d failed: %s", trial_id, exc)
                if hasattr(pbar, "set_postfix"):
                    pbar.set_postfix({"status": "FAILED"})

            self._trials.append(trial)
            if trial.status == "completed" and pipeline is not self._best_pipeline:
                del pipeline  # release memory

        if hasattr(pbar, "close"):
            pbar.close()

        total_time = time.time() - total_start

        self._results = SearchResults(
            best_params_=best_params,
            best_score_=best_score,
            best_trial_id_=best_trial_id,
            trials=[t.to_dict() for t in self._trials],
            metric=self.metric,
            total_time_s=total_time,
        )

        if verbose:
            print(self._results.summary())

        logger.info(
            "Search complete: best %s=%.4f (trial #%d)",
            self.metric,
            best_score,
            best_trial_id,
        )
        return self._results

    # ------------------------------------------------------------------
    # Scoring (held-out evaluation)
    # ------------------------------------------------------------------

    def score(self, dataset: QADataset) -> Dict[str, float]:
        """Evaluate the best pipeline on a held-out dataset.

        Must be called after :meth:`fit`.

        Args:
            dataset: Held-out QA pairs for final evaluation.

        Returns:
            Dictionary of metric scores on the held-out set.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """
        if self._best_pipeline is None:
            raise RuntimeError("No best pipeline found. Call fit() first.")

        logger.info("Scoring best pipeline on %d held-out pairs...", len(dataset))
        metrics = self._evaluate_trial(self._best_pipeline, dataset)

        logger.info("Held-out scores:")
        for k, v in sorted(metrics.items()):
            logger.info("  %s: %.4f", k, v)

        return metrics

    # ------------------------------------------------------------------
    # Config export
    # ------------------------------------------------------------------

    def save_config(self, path: str) -> None:
        """Save best params as a deployable config JSON.

        The output file nests dotted parameter names into sub-dicts so
        that it can be loaded directly by deployment tooling.

        Args:
            path: Filesystem path for the output JSON file.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """
        if self._results is None:
            raise RuntimeError("No results. Call fit() first.")

        config = self._results.to_config()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)
        logger.info("Config saved to %s", path)

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self) -> Dict[str, Any]:
        """Check Ollama connectivity, model availability, and PDF existence.

        Returns:
            A diagnostic dictionary with keys ``ollama_running``,
            ``models``, ``pdfs_exist``, and ``cache_stats``.
        """
        result: Dict[str, Any] = {
            "ollama_running": False,
            "models": [],
            "pdfs_exist": [],
        }

        try:
            import requests  # type: ignore[import-untyped]

            resp = requests.get(
                f"{self.ollama_base}/api/tags", timeout=5,
            )
            if resp.status_code == 200:
                result["ollama_running"] = True
                result["models"] = [
                    m["name"] for m in resp.json().get("models", [])
                ]
                # Check if required models are available
                required_models = {"nomic-embed-text", "llama3.2:3b"}
                available = set(result["models"])
                result["missing_models"] = list(required_models - available)
        except ImportError:
            logger.warning(
                "requests library not installed -- cannot check Ollama health"
            )
        except Exception:
            pass

        for pdf in self.pdf_paths:
            result["pdfs_exist"].append(
                {"path": pdf, "exists": os.path.exists(pdf)},
            )

        result["cache_stats"] = self.cache.stats()
        return result

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def results(self) -> Optional[SearchResults]:
        """The search results, or ``None`` if :meth:`fit` has not been called."""
        return self._results

    @property
    def best_pipeline(self) -> Optional[RAGPipeline]:
        """The best-scoring pipeline, or ``None`` if :meth:`fit` has not been called."""
        return self._best_pipeline

    @property
    def trials(self) -> List[Trial]:
        """All trials executed so far."""
        return list(self._trials)

    def __repr__(self) -> str:
        status = "fitted" if self._results is not None else "unfitted"
        return (
            f"RAGOptimizer(metric={self.metric!r}, k={self.k}, "
            f"pdfs={len(self.pdf_paths)}, status={status})"
        )
