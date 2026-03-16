"""
ragoptimizer -- RAG Hyperparameter Optimization SDK

Treats every RAG pipeline knob as a tunable hyperparameter:
chunking strategy, system prompts, embedding model, retrieval k,
temperature, and more.

Usage::

    from ragoptimizer import RAGOptimizer, GridSearch, QADataset

    dataset = QADataset.from_jsonl("qa_pairs.jsonl")
    train, val = dataset.split(val_ratio=0.2)

    space = {
        "chunker.chunk_size":    [256, 512, 1024],
        "retriever.k":           [5, 10, 50],
        "prompt.system_prompt":  [PROMPT_V1, PROMPT_V2],
        "generator.temperature": [0.0, 0.1, 0.3],
    }

    optimizer = RAGOptimizer(
        pdf_paths=["textbook.pdf"],
        search=GridSearch(space),
        metric="recall_at_k",
    )
    results = optimizer.fit(train)
    print(results.best_params_)
    final = optimizer.score(val)
"""

from __future__ import annotations

__version__ = "0.1.0"

from .optimizer import RAGOptimizer
from .search import GridSearch, RandomSearch, BayesianSearch
from .evaluation import QADataset
from .evaluation.metrics import (
    recall_at_k,
    mrr_at_k,
    rouge1_f1,
    back_reference_score,
    context_relevance,
    compute_all_metrics,
    precision_at_k,
    ndcg_at_k,
    map_at_k,
    token_f1,
    rouge2_f1,
    rougeL_f1,
    answer_completeness,
    answer_conciseness,
)
from .evaluation.evaluator import Evaluator, EvaluationReport
from .evaluation.llm_judge import (
    FaithfulnessJudge,
    AnswerRelevancyJudge,
    AnswerCorrectnessJudge,
    ContextUtilizationJudge,
    run_all_judges,
)
from .evaluation.semantic import SemanticSimilarity
from .evaluation.qa_generator import QAGenerator
from .results import SearchResults
from .core.param_space import Categorical, IntRange, FloatRange
from .components import (
    DoclingParser,
    PDFPlumberParser,
    FixedChunker,
    SentenceChunker,
    ParentChildChunker,
    OllamaEmbedder,
    HNSWIndexer,
    FAISSIndexer,
    DenseRetriever,
    SparseRetriever,
    HybridRetriever,
    IdentityReranker,
    PromptTemplate,
    OllamaGenerator,
    BitNetGenerator,
    HydeRetriever,
    MultiQueryRetriever,
    EnsembleRetriever,
    CrossEncoderReranker,
)

__all__ = [
    # Core
    "RAGOptimizer",
    # Search strategies
    "GridSearch",
    "RandomSearch",
    "BayesianSearch",
    # Evaluation — datasets
    "QADataset",
    "QAGenerator",
    # Evaluation — deterministic metrics
    "recall_at_k",
    "mrr_at_k",
    "rouge1_f1",
    "rouge2_f1",
    "rougeL_f1",
    "back_reference_score",
    "context_relevance",
    "precision_at_k",
    "ndcg_at_k",
    "map_at_k",
    "token_f1",
    "answer_completeness",
    "answer_conciseness",
    "compute_all_metrics",
    # Evaluation — Evaluator
    "Evaluator",
    "EvaluationReport",
    # Evaluation — LLM-as-Judge
    "FaithfulnessJudge",
    "AnswerRelevancyJudge",
    "AnswerCorrectnessJudge",
    "ContextUtilizationJudge",
    "run_all_judges",
    # Evaluation — Semantic
    "SemanticSimilarity",
    # Results
    "SearchResults",
    # Parameter space types
    "Categorical",
    "IntRange",
    "FloatRange",
    # Components — Parsers
    "DoclingParser",
    "PDFPlumberParser",
    # Components — Chunkers
    "FixedChunker",
    "SentenceChunker",
    "ParentChildChunker",
    # Components — Embedders
    "OllamaEmbedder",
    # Components — Indexers
    "HNSWIndexer",
    "FAISSIndexer",
    # Components — Retrievers
    "DenseRetriever",
    "SparseRetriever",
    "HybridRetriever",
    # Components — Advanced Retrievers
    "HydeRetriever",
    "MultiQueryRetriever",
    "EnsembleRetriever",
    # Components — Rerankers
    "IdentityReranker",
    "CrossEncoderReranker",
    # Components — Prompts
    "PromptTemplate",
    # Components — Generators
    "OllamaGenerator",
    "BitNetGenerator",
]
