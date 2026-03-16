from __future__ import annotations

import logging
from functools import reduce
from itertools import product
from typing import Any, Dict, Iterator, List

from ..core.param_space import (
    Categorical,
    FloatRange,
    IntRange,
    parse_space,
)

logger = logging.getLogger("ragoptimizer")

from .base import BaseSearch


class GridSearch(BaseSearch):
    """Exhaustive grid search over every parameter combination.

    Each parameter value is expanded via its ``.grid()`` method and the
    Cartesian product of all expansions is enumerated.

    Args:
        space: Parameter space dictionary.  Plain lists are automatically
            wrapped in :class:`Categorical`.
    """

    def __init__(self, space: Dict[str, Any]) -> None:
        super().__init__(space)
        self._parsed: Dict[str, Any] = parse_space(space)

    def generate_trials(self) -> Iterator[Dict[str, Any]]:
        """Yield every combination in the grid.

        Yields:
            Flat parameter dictionaries, one per grid point.
        """
        keys = sorted(self._parsed.keys())
        if not keys:
            return

        value_lists: List[List[Any]] = []
        for key in keys:
            value = self._parsed[key]
            if isinstance(value, (Categorical, IntRange, FloatRange)):
                value_lists.append(value.grid())
            else:
                value_lists.append([value])

        total = self.total_trials()
        logger.info("GridSearch: enumerating %d combinations", total)

        for combo in product(*value_lists):
            yield dict(zip(keys, combo))

    def total_trials(self) -> int:
        """Return the exact number of grid combinations."""
        if not self._parsed:
            return 0
        sizes: List[int] = []
        for value in self._parsed.values():
            if isinstance(value, (Categorical, IntRange, FloatRange)):
                sizes.append(len(value))
            else:
                sizes.append(1)
        return reduce(lambda a, b: a * b, sizes, 1)
