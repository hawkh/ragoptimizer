"""
Production RAG Evaluator — orchestrates all metric families.

Three metric tiers:
    Tier 1 (Deterministic)  — keyword metrics, ROUGE, F1. Fast, free, always available.
    Tier 2 (Semantic)       — embedding cosine similarity. Requires Ollama embedder.
    Tier 3 (LLM-as-Judge)   — faithfulness, relevancy, correctness. Requires Ollama LLM.

The Evaluator runs whichever tiers the user requests, aggregates per-question
results with mean/std/95% CI, and produces a structured EvaluationReport.

Usage::

    evaluator = Evaluator(model="llama3.2:3b", embed_model="nomic-embed-text")
    report = evaluator.evaluate(pipeline, dataset, tiers=[1, 2, 3])
    report.print_summary()
    report.save("eval_report.json")
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .dataset import QADataset, QAPair
from .metrics import compute_all_metrics
from .llm_judge import (
    FaithfulnessJudge,
    AnswerRelevancyJudge,
    AnswerCorrectnessJudge,
    ContextUtilizationJudge,
    JudgeResult,
    run_all_judges,
)
from .semantic import SemanticSimilarity

logger = logging.getLogger("ragoptimizer.evaluation.evaluator")


# ═══════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════


@dataclass
class QuestionResult:
    """Evaluation result for a single question."""

    question: str
    reference: str
    answer: str
    metrics: Dict[str, float]
    judge_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class MetricSummary:
    """Aggregate statistics for a single metric across all questions."""

    name: str
    mean: float
    std: float
    ci_lower: float  # 95% CI lower bound
    ci_upper: float  # 95% CI upper bound
    min_val: float
    max_val: float
    n: int


@dataclass
class EvaluationReport:
    """Complete evaluation report with per-question and aggregate results."""

    # Aggregate stats
    summaries: Dict[str, MetricSummary]
    # Per-question details
    question_results: List[QuestionResult]
    # Metadata
    tiers_used: List[int]
    dataset_name: str
    n_questions: int
    n_errors: int
    total_time_s: float
    config: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self) -> None:
        """Print a formatted summary table."""
        header = f"\n{'Metric':<35s} {'Mean':>7s} {'Std':>7s} {'95% CI':>17s} {'Min':>7s} {'Max':>7s}"
        sep = "-" * 85
        print(header)
        print(sep)

        tier_labels = {
            "precision_at_": "Retrieval",
            "recall_at_": "Retrieval",
            "mrr_at_": "Retrieval",
            "ndcg_at_": "Retrieval",
            "map_at_": "Retrieval",
            "hit_rate": "Retrieval",
            "context_relevance": "Retrieval",
            "token_f1": "Generation",
            "exact_match": "Generation",
            "rouge": "Generation",
            "answer_": "Grounding",
            "back_ref": "Grounding",
            "semantic_": "Semantic",
            "faithfulness": "LLM-Judge",
            "answer_relevancy": "LLM-Judge",
            "answer_correctness": "LLM-Judge",
            "context_utilization": "LLM-Judge",
        }

        current_tier = ""
        for name, s in sorted(self.summaries.items()):
            # Determine tier label
            tier = "Other"
            for prefix, label in tier_labels.items():
                if name.startswith(prefix) or prefix in name:
                    tier = label
                    break
            if tier != current_tier:
                current_tier = tier
                print(f"\n  [{tier}]")

            ci = f"[{s.ci_lower:.4f}, {s.ci_upper:.4f}]"
            print(
                f"  {name:<33s} {s.mean:>7.4f} {s.std:>7.4f} {ci:>17s} {s.min_val:>7.4f} {s.max_val:>7.4f}"
            )

        print(sep)
        print(
            f"  {self.n_questions} questions | {self.n_errors} errors | "
            f"{self.total_time_s:.1f}s total | tiers: {self.tiers_used}"
        )
        print()

    def save(self, path: str) -> None:
        """Save full report to JSON."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        data = {
            "summaries": {
                name: asdict(s) for name, s in self.summaries.items()
            },
            "question_results": [
                {
                    "question": qr.question,
                    "reference": qr.reference,
                    "answer": qr.answer,
                    "metrics": qr.metrics,
                    "judge_results": qr.judge_results,
                    "latency_ms": qr.latency_ms,
                    "error": qr.error,
                }
                for qr in self.question_results
            ],
            "metadata": {
                "tiers_used": self.tiers_used,
                "dataset_name": self.dataset_name,
                "n_questions": self.n_questions,
                "n_errors": self.n_errors,
                "total_time_s": self.total_time_s,
                "config": self.config,
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("Report saved to %s", path)

    @classmethod
    def load(cls, path: str) -> EvaluationReport:
        """Load report from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        summaries = {
            name: MetricSummary(**s) for name, s in data["summaries"].items()
        }
        question_results = [
            QuestionResult(**qr) for qr in data["question_results"]
        ]
        meta = data["metadata"]
        return cls(
            summaries=summaries,
            question_results=question_results,
            tiers_used=meta["tiers_used"],
            dataset_name=meta["dataset_name"],
            n_questions=meta["n_questions"],
            n_errors=meta["n_errors"],
            total_time_s=meta["total_time_s"],
            config=meta.get("config", {}),
        )

    def get_worst(self, metric: str, n: int = 5) -> List[QuestionResult]:
        """Return the n worst-scoring questions for a given metric."""
        scored = [
            (qr.metrics.get(metric, 0.0), qr) for qr in self.question_results
        ]
        scored.sort(key=lambda x: x[0])
        return [qr for _, qr in scored[:n]]

    def get_best(self, metric: str, n: int = 5) -> List[QuestionResult]:
        """Return the n best-scoring questions for a given metric."""
        scored = [
            (qr.metrics.get(metric, 0.0), qr) for qr in self.question_results
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [qr for _, qr in scored[:n]]

    def compare_metrics(self, other: EvaluationReport) -> Dict[str, Dict[str, float]]:
        """Compare two reports. Returns delta and relative improvement per metric."""
        result: Dict[str, Dict[str, float]] = {}
        shared = set(self.summaries.keys()) & set(other.summaries.keys())
        for name in sorted(shared):
            a = self.summaries[name].mean
            b = other.summaries[name].mean
            delta = a - b
            rel = delta / b if b != 0 else 0.0
            result[name] = {"self": a, "other": b, "delta": delta, "relative": rel}
        return result


# ═══════════════════════════════════════════════════════════════
# STATISTICS HELPERS
# ═══════════════════════════════════════════════════════════════


def _compute_summary(name: str, values: List[float]) -> MetricSummary:
    """Compute mean, std, 95% CI for a list of metric values."""
    n = len(values)
    if n == 0:
        return MetricSummary(
            name=name, mean=0.0, std=0.0, ci_lower=0.0, ci_upper=0.0,
            min_val=0.0, max_val=0.0, n=0,
        )
    arr = np.array(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    # 95% CI using t-distribution approximation
    # For n >= 30, z=1.96; for smaller n, use conservative z=2.0
    z = 1.96 if n >= 30 else 2.0
    se = std / math.sqrt(n) if n > 0 else 0.0
    ci_lower = mean - z * se
    ci_upper = mean + z * se

    return MetricSummary(
        name=name,
        mean=mean,
        std=std,
        ci_lower=max(0.0, ci_lower),  # metrics are [0, 1]
        ci_upper=min(1.0, ci_upper),
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
        n=n,
    )


# ═══════════════════════════════════════════════════════════════
# EVALUATOR
# ═══════════════════════════════════════════════════════════════


class Evaluator:
    """
    Production RAG Evaluator — runs all metric tiers on a pipeline + dataset.

    Tiers:
        1 — Deterministic (keyword, ROUGE, F1). Always available. ~0ms/question.
        2 — Semantic (embedding cosine similarity). Requires Ollama embedder. ~200ms/q.
        3 — LLM-as-Judge (faithfulness, relevancy, correctness). Requires Ollama LLM. ~2s/q.

    Args:
        model: Ollama LLM model for tier 3 (judge) and QA generation.
        embed_model: Ollama embedding model for tier 2 (semantic).
        base_url: Ollama API base URL.
        k: Retrieval depth for @k metrics.

    Usage::

        evaluator = Evaluator()
        report = evaluator.evaluate(pipeline, dataset, tiers=[1, 2, 3])
        report.print_summary()
        report.save("report.json")
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        embed_model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        k: int = 5,
    ) -> None:
        self.model = model
        self.embed_model = embed_model
        self.base_url = base_url
        self.k = k

        # Initialize tier-2 and tier-3 components lazily
        self._semantic: Optional[SemanticSimilarity] = None
        self._judges_initialized: bool = False
        self._faithfulness: Optional[FaithfulnessJudge] = None
        self._relevancy: Optional[AnswerRelevancyJudge] = None
        self._correctness: Optional[AnswerCorrectnessJudge] = None
        self._utilization: Optional[ContextUtilizationJudge] = None

    def _init_semantic(self) -> SemanticSimilarity:
        if self._semantic is None:
            self._semantic = SemanticSimilarity(
                model=self.embed_model, base_url=self.base_url,
            )
        return self._semantic

    def _init_judges(self) -> None:
        if not self._judges_initialized:
            self._faithfulness = FaithfulnessJudge(
                model=self.model, base_url=self.base_url,
            )
            self._relevancy = AnswerRelevancyJudge(
                model=self.model, base_url=self.base_url,
            )
            self._correctness = AnswerCorrectnessJudge(
                model=self.model, base_url=self.base_url,
            )
            self._utilization = ContextUtilizationJudge(
                model=self.model, base_url=self.base_url,
            )
            self._judges_initialized = True

    # ─────────────────────────────────────────────────────────
    # Per-question evaluation
    # ─────────────────────────────────────────────────────────

    def _evaluate_question(
        self,
        question: str,
        answer: str,
        reference: str,
        chunks: List[Dict],
        tiers: List[int],
    ) -> QuestionResult:
        """Evaluate a single question across requested tiers."""
        all_metrics: Dict[str, float] = {}
        judge_details: Dict[str, Dict[str, Any]] = {}
        t0 = time.time()

        # ── Tier 1: Deterministic ──
        if 1 in tiers:
            det = compute_all_metrics(question, answer, reference, chunks, k=self.k)
            all_metrics.update(det)

        # ── Tier 2: Semantic ──
        if 2 in tiers:
            try:
                sem = self._init_semantic()
                sem_metrics = sem.compute_all(
                    question, answer, reference, chunks, k=self.k,
                )
                # Remove latency key from metrics dict
                sem_latency = sem_metrics.pop("semantic_eval_latency_ms", 0.0)
                all_metrics.update(sem_metrics)
            except Exception as e:
                logger.warning("Semantic evaluation failed: %s", e)

        # ── Tier 3: LLM-as-Judge ──
        if 3 in tiers:
            try:
                self._init_judges()
                assert self._faithfulness is not None
                assert self._relevancy is not None
                assert self._correctness is not None
                assert self._utilization is not None

                faith = self._faithfulness.score(answer, chunks)
                relev = self._relevancy.score(question, answer)
                correct = self._correctness.score(question, answer, reference)
                util = self._utilization.score(question, answer, chunks)

                all_metrics["faithfulness"] = faith.score
                all_metrics["answer_relevancy"] = relev.score
                all_metrics["answer_correctness"] = correct.score
                all_metrics["context_utilization"] = util.score

                judge_details = {
                    "faithfulness": {
                        "score": faith.score,
                        "verdict": faith.verdict,
                        "reasoning": faith.reasoning,
                    },
                    "answer_relevancy": {
                        "score": relev.score,
                        "verdict": relev.verdict,
                        "reasoning": relev.reasoning,
                    },
                    "answer_correctness": {
                        "score": correct.score,
                        "verdict": correct.verdict,
                        "reasoning": correct.reasoning,
                    },
                    "context_utilization": {
                        "score": util.score,
                        "verdict": util.verdict,
                        "reasoning": util.reasoning,
                    },
                }
            except Exception as e:
                logger.warning("LLM judge evaluation failed: %s", e)

        latency = (time.time() - t0) * 1000
        return QuestionResult(
            question=question,
            reference=reference,
            answer=answer,
            metrics=all_metrics,
            judge_results=judge_details,
            latency_ms=latency,
        )

    # ─────────────────────────────────────────────────────────
    # Full evaluation
    # ─────────────────────────────────────────────────────────

    def evaluate(
        self,
        pipeline: Any,
        dataset: QADataset,
        tiers: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> EvaluationReport:
        """
        Run full evaluation of a pipeline against a dataset.

        Args:
            pipeline: A RAGPipeline (must have been ingested). Must have
                a ``.query(question)`` method returning ``(answer, chunks, timing)``.
            dataset: QA evaluation dataset.
            tiers: Which metric tiers to run. Default ``[1]`` (deterministic only).
                Pass ``[1, 2, 3]`` for full evaluation.
            verbose: Show progress bar.

        Returns:
            EvaluationReport with per-question and aggregate results.
        """
        tiers = tiers or [1]
        total_start = time.time()

        logger.info(
            "Evaluating %d questions, tiers=%s, k=%d",
            len(dataset), tiers, self.k,
        )

        results: List[QuestionResult] = []
        n_errors = 0

        # Progress bar
        try:
            from tqdm import tqdm
            pbar: Any = tqdm(dataset, desc="Evaluating", disable=not verbose)
        except ImportError:
            pbar = dataset

        for pair in pbar:
            try:
                answer, chunks, timing = pipeline.query(pair.question)
                qr = self._evaluate_question(
                    question=pair.question,
                    answer=answer,
                    reference=pair.answer,
                    chunks=chunks,
                    tiers=tiers,
                )
                results.append(qr)
            except Exception as e:
                logger.warning("Evaluation error on '%s': %s", pair.question[:50], e)
                results.append(
                    QuestionResult(
                        question=pair.question,
                        reference=pair.answer,
                        answer="",
                        metrics={},
                        error=str(e),
                    )
                )
                n_errors += 1

        if hasattr(pbar, "close"):
            pbar.close()

        # ── Aggregate ──
        # Collect all metric names across all results
        all_metric_names: set = set()
        for qr in results:
            all_metric_names.update(qr.metrics.keys())

        summaries: Dict[str, MetricSummary] = {}
        for name in sorted(all_metric_names):
            values = [qr.metrics[name] for qr in results if name in qr.metrics]
            summaries[name] = _compute_summary(name, values)

        total_time = time.time() - total_start

        report = EvaluationReport(
            summaries=summaries,
            question_results=results,
            tiers_used=tiers,
            dataset_name=dataset.name,
            n_questions=len(dataset),
            n_errors=n_errors,
            total_time_s=total_time,
            config={
                "model": self.model,
                "embed_model": self.embed_model,
                "k": self.k,
            },
        )

        if verbose:
            report.print_summary()

        return report

    def evaluate_answers(
        self,
        questions: List[str],
        answers: List[str],
        references: List[str],
        chunks_list: Optional[List[List[Dict]]] = None,
        tiers: Optional[List[int]] = None,
    ) -> EvaluationReport:
        """
        Evaluate pre-computed answers (no pipeline needed).

        Useful when you already have answers from a deployed system and want
        to evaluate them without running the full RAG pipeline.

        Args:
            questions: List of questions.
            answers: List of generated answers.
            references: List of ground truth answers.
            chunks_list: Optional list of retrieved chunk lists per question.
            tiers: Metric tiers to run.

        Returns:
            EvaluationReport.
        """
        tiers = tiers or [1]
        if chunks_list is None:
            chunks_list = [[] for _ in questions]

        total_start = time.time()
        results: List[QuestionResult] = []

        for q, a, r, c in zip(questions, answers, references, chunks_list):
            qr = self._evaluate_question(q, a, r, c, tiers)
            results.append(qr)

        all_metric_names: set = set()
        for qr in results:
            all_metric_names.update(qr.metrics.keys())

        summaries: Dict[str, MetricSummary] = {}
        for name in sorted(all_metric_names):
            values = [qr.metrics[name] for qr in results if name in qr.metrics]
            summaries[name] = _compute_summary(name, values)

        return EvaluationReport(
            summaries=summaries,
            question_results=results,
            tiers_used=tiers,
            dataset_name="precomputed",
            n_questions=len(questions),
            n_errors=sum(1 for qr in results if qr.error),
            total_time_s=time.time() - total_start,
            config={"model": self.model, "embed_model": self.embed_model, "k": self.k},
        )
