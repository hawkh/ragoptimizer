from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger("ragoptimizer")


@dataclass
class Trial:
    """A single hyperparameter trial.

    Tracks parameter values, resulting metrics, timing information, and
    lifecycle status for one evaluation within a search run.

    Attributes:
        trial_id: Unique integer identifier for this trial.
        params: Flat dictionary mapping dotted param names to concrete values
            (e.g. ``{"chunker.chunk_size": 512}``).
        metrics: Evaluation metrics produced after running the trial
            (e.g. ``{"recall_at_5": 0.82}``).
        timing: Timing breakdowns in milliseconds
            (e.g. ``{"embed_ms": 4200}``).
        status: Lifecycle state — one of ``"pending"``, ``"running"``,
            ``"completed"``, or ``"failed"``.
        error: Error message if the trial failed, else ``None``.
        start_time: Epoch timestamp when :meth:`start` was called.
        end_time: Epoch timestamp when :meth:`complete` or :meth:`fail` was
            called.
    """

    trial_id: int
    params: Dict[str, Any]
    metrics: Dict[str, float] = field(default_factory=dict)
    timing: Dict[str, float] = field(default_factory=dict)
    status: str = "pending"
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    def start(self) -> None:
        """Transition the trial to *running* and record the start time."""
        self.status = "running"
        self.start_time = time.time()
        logger.debug("Trial %d started", self.trial_id)

    def complete(
        self,
        metrics: Dict[str, float],
        timing: Dict[str, float] | None = None,
    ) -> None:
        """Mark the trial as *completed* and store results.

        Args:
            metrics: Evaluation metrics (e.g. recall, precision).
            timing: Optional timing breakdown in milliseconds.
        """
        self.status = "completed"
        self.end_time = time.time()
        self.metrics = metrics
        self.timing = timing or {}
        logger.debug(
            "Trial %d completed in %.2fs — metrics=%s",
            self.trial_id,
            self.duration_s,
            self.metrics,
        )

    def fail(self, error: str) -> None:
        """Mark the trial as *failed* and record the error message.

        Args:
            error: Human-readable description of the failure.
        """
        self.status = "failed"
        self.end_time = time.time()
        self.error = error
        logger.warning("Trial %d failed: %s", self.trial_id, error)

    @property
    def duration_s(self) -> float:
        """Wall-clock duration in seconds, or ``0.0`` if not yet timed."""
        if self.start_time is not None and self.end_time is not None:
            return self.end_time - self.start_time
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the trial to a plain dictionary.

        Returns:
            A JSON-friendly dictionary containing all trial state.
        """
        return {
            "trial_id": self.trial_id,
            "params": self.params,
            "metrics": self.metrics,
            "timing": self.timing,
            "status": self.status,
            "duration_s": self.duration_s,
            "error": self.error,
        }

    def __repr__(self) -> str:
        metric_str = ", ".join(f"{k}={v:.4f}" for k, v in self.metrics.items())
        return (
            f"Trial(id={self.trial_id}, status={self.status}, "
            f"duration={self.duration_s:.2f}s, {metric_str})"
        )
