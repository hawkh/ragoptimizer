from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ragoptimizer.results")


@dataclass
class SearchResults:
    """Results from a hyperparameter search.

    Stores trial history, best parameters, and provides utilities for
    summarization, visualization, serialization, and config export.
    """

    best_params_: Dict[str, Any]
    best_score_: float
    best_trial_id_: int
    trials: List[Dict[str, Any]]  # list of Trial.to_dict()
    metric: str  # which metric was optimized
    total_time_s: float

    @property
    def cv_results_(self):
        """Return results as a pandas DataFrame (if pandas is available).

        Falls back to returning the raw trials list if pandas is not installed.
        Each row includes trial_id, status, duration, all params (prefixed with
        ``param_``), all metrics (prefixed with ``metric_``), and all timing
        entries (prefixed with ``timing_``).
        """
        try:
            import pandas as pd

            rows = []
            for t in self.trials:
                row: Dict[str, Any] = {
                    "trial_id": t["trial_id"],
                    "status": t["status"],
                    "duration_s": t["duration_s"],
                }
                row.update({f"param_{k}": v for k, v in t.get("params", {}).items()})
                row.update({f"metric_{k}": v for k, v in t.get("metrics", {}).items()})
                row.update({f"timing_{k}": v for k, v in t.get("timing", {}).items()})
                rows.append(row)
            return pd.DataFrame(rows).sort_values(f"metric_{self.metric}", ascending=False)
        except ImportError:
            logger.warning("pandas not installed — returning raw list instead of DataFrame")
            return self.trials

    def summary(self) -> str:
        """Return a formatted text summary of the search results."""
        lines = [
            f"{'=' * 60}",
            f"Search Results — optimized: {self.metric}",
            f"{'=' * 60}",
            f"Best score  : {self.best_score_:.4f}",
            f"Best trial  : #{self.best_trial_id_}",
            f"Total trials: {len(self.trials)}",
            f"Total time  : {self.total_time_s:.1f}s",
            "",
            "Best params:",
        ]
        for k, v in sorted(self.best_params_.items()):
            v_str = repr(v) if isinstance(v, str) else str(v)
            lines.append(f"  {k:40s} = {v_str}")

        # Top 5 trials
        completed = [t for t in self.trials if t.get("status") == "completed"]
        sorted_trials = sorted(
            completed,
            key=lambda t: t.get("metrics", {}).get(self.metric, 0),
            reverse=True,
        )
        if sorted_trials:
            lines.extend(["", "Top 5 trials:"])
            lines.append(f"  {'#':>4} | {self.metric:>12} | {'duration':>10} | key params")
            lines.append(f"  {'-' * 4}-+-{'-' * 12}-+-{'-' * 10}-+-{'-' * 30}")
            for t in sorted_trials[:5]:
                score = t.get("metrics", {}).get(self.metric, 0)
                dur = t.get("duration_s", 0)
                # Show up to 3 key varying params
                param_str = ", ".join(
                    f"{k.split('.')[-1]}={v}" for k, v in list(t.get("params", {}).items())[:3]
                )
                lines.append(f"  {t['trial_id']:>4} | {score:>12.4f} | {dur:>8.1f}s | {param_str}")

        lines.append(f"{'=' * 60}")
        return "\n".join(lines)

    def plot(self, metric: Optional[str] = None) -> None:
        """Plot metric across trials (requires matplotlib).

        Produces two subplots: score per trial (bar chart) and
        cumulative best score (convergence line).
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed — cannot plot")
            return

        metric = metric or self.metric
        completed = [t for t in self.trials if t.get("status") == "completed"]
        ids = [t["trial_id"] for t in completed]
        scores = [t.get("metrics", {}).get(metric, 0) for t in completed]

        if not ids:
            logger.warning("No completed trials to plot")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: score per trial
        axes[0].bar(ids, scores, alpha=0.7)
        axes[0].axhline(
            y=self.best_score_, color="r", linestyle="--", label=f"best={self.best_score_:.4f}"
        )
        axes[0].set_xlabel("Trial ID")
        axes[0].set_ylabel(metric)
        axes[0].set_title(f"{metric} per trial")
        axes[0].legend()

        # Right: cumulative best
        cum_best = []
        best_so_far = 0.0
        for s in scores:
            best_so_far = max(best_so_far, s)
            cum_best.append(best_so_far)
        axes[1].plot(ids, cum_best, "g-o", markersize=3)
        axes[1].set_xlabel("Trial ID")
        axes[1].set_ylabel(f"Best {metric} so far")
        axes[1].set_title("Convergence")

        plt.tight_layout()
        plt.show()

    def save(self, path: str) -> None:
        """Save results to a JSON file."""
        data = {
            "best_params": self.best_params_,
            "best_score": self.best_score_,
            "best_trial_id": self.best_trial_id_,
            "metric": self.metric,
            "total_time_s": self.total_time_s,
            "n_trials": len(self.trials),
            "trials": self.trials,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("Results saved to %s", path)

    @classmethod
    def load(cls, path: str) -> SearchResults:
        """Load results from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            best_params_=data["best_params"],
            best_score_=data["best_score"],
            best_trial_id_=data["best_trial_id"],
            trials=data["trials"],
            metric=data["metric"],
            total_time_s=data["total_time_s"],
        )

    def to_config(self) -> Dict[str, Any]:
        """Export best params as a deployable config dict.

        Parameters with dotted names (e.g. ``chunking.chunk_size``) are nested
        into sub-dicts. Flat parameter names remain at the top level.
        Includes ``_optimized_metric`` and ``_optimized_score`` metadata.
        """
        config: Dict[str, Any] = {}
        for key, value in self.best_params_.items():
            parts = key.split(".")
            if len(parts) == 2:
                stage, param = parts
                config.setdefault(stage, {})[param] = value
            else:
                config[key] = value
        config["_optimized_metric"] = self.metric
        config["_optimized_score"] = self.best_score_
        return config
