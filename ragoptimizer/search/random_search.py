from __future__ import annotations

import logging
import random as _random_module
from typing import Any, Dict, Iterator

from ..core.param_space import (
    Categorical,
    FloatRange,
    IntRange,
    parse_space,
)

logger = logging.getLogger("ragoptimizer")

from .base import BaseSearch


class RandomSearch(BaseSearch):
    """Random sampling of the parameter space.

    For each trial, every parameter is independently sampled from its
    distribution.  A fixed seed ensures reproducibility across runs.

    Args:
        space: Parameter space dictionary.  Plain lists are automatically
            wrapped in :class:`Categorical`.
        n_trials: Number of random parameter combinations to sample.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        space: Dict[str, Any],
        n_trials: int = 50,
        seed: int = 42,
    ) -> None:
        super().__init__(space)
        self.n_trials = n_trials
        self.seed = seed
        self._parsed: Dict[str, Any] = parse_space(space)

    def generate_trials(self) -> Iterator[Dict[str, Any]]:
        """Yield *n_trials* randomly sampled parameter combinations.

        Yields:
            Flat parameter dictionaries, one per sampled trial.
        """
        rng = _random_module.Random(self.seed)
        keys = sorted(self._parsed.keys())

        logger.info("RandomSearch: sampling %d trials (seed=%d)", self.n_trials, self.seed)

        for _ in range(self.n_trials):
            params: Dict[str, Any] = {}
            for key in keys:
                value = self._parsed[key]
                if isinstance(value, (Categorical, IntRange, FloatRange)):
                    params[key] = value.sample(rng)
                else:
                    params[key] = value
            yield params

    def total_trials(self) -> int:
        """Return the configured number of random trials."""
        return self.n_trials
