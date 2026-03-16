from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator

logger = logging.getLogger("ragoptimizer")


class BaseSearch(ABC):
    """Abstract base class for all search strategies.

    Subclasses must implement :meth:`generate_trials` and
    :meth:`total_trials`.  Optionally override :meth:`report_result` when the
    strategy is adaptive (e.g. Bayesian optimisation).

    Args:
        space: Raw parameter space dictionary.  Values may be plain lists,
            :class:`~ragoptimizer.core.param_space.Categorical`,
            :class:`~ragoptimizer.core.param_space.IntRange`,
            :class:`~ragoptimizer.core.param_space.FloatRange`, or fixed
            scalars.
    """

    def __init__(self, space: Dict[str, Any]) -> None:
        self.space = space

    @abstractmethod
    def generate_trials(self) -> Iterator[Dict[str, Any]]:
        """Yield flat parameter dictionaries to evaluate.

        Each dictionary maps dotted parameter names to concrete values
        (e.g. ``{"chunker.chunk_size": 512, "embedder.model": "bge-small"}``).
        """

    def report_result(self, trial_id: int, metrics: Dict[str, float]) -> None:
        """Report evaluation metrics for a completed trial.

        The default implementation is a no-op.  Override in adaptive search
        strategies (e.g. :class:`BayesianSearch`) that use prior results to
        guide future suggestions.

        Args:
            trial_id: Zero-based index of the trial that was evaluated.
            metrics: Metric name -> value mapping produced by the evaluator.
        """

    @abstractmethod
    def total_trials(self) -> int:
        """Return the total number of trials this strategy will produce.

        For exhaustive strategies (grid search) this is exact.  For stochastic
        strategies (random, Bayesian) this is the configured budget.
        """
