from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from functools import reduce
from typing import Any, Dict, List

logger = logging.getLogger("ragoptimizer")


@dataclass
class Categorical:
    """A categorical parameter with explicit choices.

    Attributes:
        choices: List of allowed values for this parameter.
    """

    choices: List[Any]

    def sample(self, rng: random.Random | None = None) -> Any:
        """Return a randomly selected choice.

        Args:
            rng: Optional seeded ``random.Random`` instance for reproducibility.

        Returns:
            One element drawn uniformly from *choices*.
        """
        r = rng or random
        return r.choice(self.choices)

    def grid(self) -> List[Any]:
        """Return all choices as a list (identity for grid search)."""
        return list(self.choices)

    def __len__(self) -> int:
        return len(self.choices)


@dataclass
class IntRange:
    """Integer parameter with inclusive min/max and optional step.

    Attributes:
        low: Lower bound (inclusive).
        high: Upper bound (inclusive).
        step: Step between successive values. Defaults to 1.
    """

    low: int
    high: int
    step: int = 1

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"IntRange: low ({self.low}) must be <= high ({self.high})")

    def sample(self, rng: random.Random | None = None) -> int:
        """Return a randomly selected integer from the range.

        Args:
            rng: Optional seeded ``random.Random`` instance for reproducibility.

        Returns:
            An integer in ``[low, high]`` aligned to *step*.
        """
        r = rng or random
        values = list(range(self.low, self.high + 1, self.step))
        return r.choice(values)

    def grid(self) -> List[int]:
        """Return every integer in the range as a list."""
        return list(range(self.low, self.high + 1, self.step))

    def __len__(self) -> int:
        return len(self.grid())


@dataclass
class FloatRange:
    """Float parameter with min/max, optional log-scale, and grid resolution.

    Attributes:
        low: Lower bound (inclusive).
        high: Upper bound (inclusive).
        num_points: Number of evenly-spaced points for grid search.
        log_scale: If ``True``, sampling is performed in log-space.
    """

    low: float
    high: float
    num_points: int = 5
    log_scale: bool = False

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"FloatRange: low ({self.low}) must be <= high ({self.high})")
        if self.num_points < 1:
            raise ValueError("num_points must be >= 1")

    def sample(self, rng: random.Random | None = None) -> float:
        """Return a randomly sampled float from the range.

        Args:
            rng: Optional seeded ``random.Random`` instance for reproducibility.

        Returns:
            A float in ``[low, high]``. When *log_scale* is ``True`` the value
            is drawn uniformly in log-space and then exponentiated.
        """
        r = rng or random
        if self.log_scale:
            log_low = math.log(self.low)
            log_high = math.log(self.high)
            return math.exp(r.uniform(log_low, log_high))
        return r.uniform(self.low, self.high)

    def grid(self) -> List[float]:
        """Return *num_points* evenly-spaced floats spanning ``[low, high]``.

        When *log_scale* is ``True`` the points are evenly spaced in
        log-space.
        """
        if self.num_points == 1:
            return [self.low]
        if self.log_scale:
            log_low = math.log(self.low)
            log_high = math.log(self.high)
            log_step = (log_high - log_low) / (self.num_points - 1)
            return [
                round(math.exp(log_low + i * log_step), 6)
                for i in range(self.num_points)
            ]
        step = (self.high - self.low) / (self.num_points - 1)
        return [round(self.low + i * step, 6) for i in range(self.num_points)]

    def __len__(self) -> int:
        return self.num_points


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SPACE_TYPES = (Categorical, IntRange, FloatRange)


def parse_space(space: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a search-space dictionary.

    Rules applied to each value:

    * ``list`` / ``tuple``  -> wrapped in :class:`Categorical`
    * :class:`Categorical`, :class:`IntRange`, :class:`FloatRange` -> pass-through
    * Any other single value -> wrapped in ``Categorical([value])``

    Args:
        space: Raw parameter space mapping. Keys are dotted parameter names
            (e.g. ``"chunker.chunk_size"``).

    Returns:
        A new dictionary with every value normalised to a space type or a
        fixed scalar.
    """
    if not space:
        logger.warning("Empty parameter space — search will produce 1 trial with defaults")
    parsed: Dict[str, Any] = {}
    for key, value in space.items():
        if isinstance(value, _SPACE_TYPES):
            parsed[key] = value
        elif isinstance(value, (list, tuple)):
            parsed[key] = Categorical(list(value))
        else:
            # Fixed scalar value — wrap so grid() / sample() work uniformly.
            parsed[key] = Categorical([value])
    return parsed


def space_size(space: Dict[str, Any]) -> int:
    """Return the total number of grid-search combinations for *space*.

    Each value is first normalised via :func:`parse_space`. The result is the
    Cartesian-product size across all parameters.

    Args:
        space: Raw or already-parsed parameter space mapping.

    Returns:
        Total number of distinct parameter combinations.
    """
    parsed = parse_space(space)
    if not parsed:
        return 1
    sizes = []
    for value in parsed.values():
        if isinstance(value, _SPACE_TYPES):
            sizes.append(len(value))
        else:
            sizes.append(1)
    return reduce(lambda a, b: a * b, sizes, 1)
