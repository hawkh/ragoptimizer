from __future__ import annotations

import abc
import hashlib
import json
import logging
from typing import Any, Dict

logger = logging.getLogger("ragoptimizer")


class BaseComponent(abc.ABC):
    """Abstract base class for all RAG pipeline components.

    Every component must implement a ``name`` property, parameter
    accessors (``get_params`` / ``set_params``), and a ``__call__``
    method that performs the component's main operation.
    """

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable component name (e.g. ``'FixedChunker'``)."""
        ...

    @abc.abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Return current tunable parameters as a flat dictionary."""
        ...

    @abc.abstractmethod
    def set_params(self, **params: Any) -> None:
        """Update tunable parameters from keyword arguments."""
        ...

    @abc.abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the component's main operation."""
        ...

    # ------------------------------------------------------------------
    # Default implementation
    # ------------------------------------------------------------------

    def param_hash(self) -> str:
        """Return a deterministic 16-char hex hash of sorted parameters.

        Uses SHA-256 over the JSON-encoded sorted parameter dict so that
        identical configurations always yield the same hash regardless
        of insertion order.
        """
        params = self.get_params()
        canonical = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def __repr__(self) -> str:
        params = self.get_params()
        param_str = ", ".join(f"{k}={v!r}" for k, v in params.items())
        return f"{self.name}({param_str})"
