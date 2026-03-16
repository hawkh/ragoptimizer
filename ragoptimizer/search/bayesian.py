from __future__ import annotations

import logging
from typing import Any, Dict, Iterator

from ..core.param_space import (
    Categorical,
    FloatRange,
    IntRange,
    parse_space,
)

logger = logging.getLogger("ragoptimizer")

from .base import BaseSearch


class BayesianSearch(BaseSearch):
    """Bayesian optimisation via Optuna's TPE sampler.

    Each trial is suggested based on the results of all preceding trials,
    making this strategy more sample-efficient than grid or random search for
    expensive evaluation functions.

    The caller is expected to iterate :meth:`generate_trials`, evaluate the
    yielded parameters, and call :meth:`report_result` before advancing the
    iterator to the next trial.

    Example::

        search = BayesianSearch(space, n_trials=30, metric="recall_at_5")
        gen = search.generate_trials()
        for trial_id, params in enumerate(gen):
            metrics = evaluate(params)
            search.report_result(trial_id, metrics)

    Args:
        space: Parameter space dictionary.
        n_trials: Total evaluation budget.
        metric: Name of the metric to optimise (must appear in the dict
            passed to :meth:`report_result`).
        direction: ``"maximize"`` or ``"minimize"``.
        seed: Random seed for the TPE sampler.
    """

    def __init__(
        self,
        space: Dict[str, Any],
        n_trials: int = 50,
        metric: str = "recall_at_k",
        direction: str = "maximize",
        seed: int = 42,
    ) -> None:
        super().__init__(space)
        self.n_trials = n_trials
        self.metric = metric
        self.direction = direction
        self.seed = seed
        self._pending_trial: Any = None  # optuna.trial.Trial
        self._pending_study: Any = None  # optuna.study.Study
        self._results: Dict[int, float] = {}

    def generate_trials(self) -> Iterator[Dict[str, Any]]:
        """Yield parameter suggestions one at a time.

        After each ``yield`` the caller **must** invoke
        :meth:`report_result` with the evaluation metrics so that subsequent
        suggestions are informed by observed performance.

        Raises:
            ImportError: If ``optuna`` is not installed.

        Yields:
            Flat parameter dictionaries suggested by the TPE sampler.
        """
        try:
            import optuna
        except ImportError:
            raise ImportError(
                "BayesianSearch requires optuna. Install it with: pip install optuna"
            )

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction=self.direction, sampler=sampler)
        parsed = parse_space(self.space)

        logger.info(
            "BayesianSearch: running %d trials optimising %s (%s)",
            self.n_trials,
            self.metric,
            self.direction,
        )

        for i in range(self.n_trials):
            trial = study.ask()
            params: Dict[str, Any] = {}

            for key in sorted(parsed.keys()):
                space_def = parsed[key]
                if isinstance(space_def, Categorical):
                    params[key] = trial.suggest_categorical(key, space_def.choices)
                elif isinstance(space_def, IntRange):
                    params[key] = trial.suggest_int(
                        key, space_def.low, space_def.high, step=space_def.step
                    )
                elif isinstance(space_def, FloatRange):
                    params[key] = trial.suggest_float(
                        key,
                        space_def.low,
                        space_def.high,
                        log=space_def.log_scale,
                    )
                else:
                    # Fixed scalar — nothing to suggest.
                    params[key] = space_def

            self._pending_trial = trial
            self._pending_study = study

            yield params

            # After the caller resumes the generator it should have called
            # report_result(i, metrics).  Feed the observed value to Optuna.
            if i in self._results:
                study.tell(trial, self._results[i])
                logger.debug(
                    "BayesianSearch: trial %d reported %.4f", i, self._results[i]
                )
            else:
                # Caller did not report — treat as failed so Optuna can still
                # proceed without blocking.
                logger.warning(
                    "BayesianSearch: trial %d has no reported result; "
                    "marking as failed in the study",
                    i,
                )
                study.tell(trial, state=optuna.trial.TrialState.FAIL)

    def report_result(self, trial_id: int, metrics: Dict[str, float]) -> None:
        """Feed evaluation metrics back to the Bayesian optimiser.

        This **must** be called after each parameter dict is yielded by
        :meth:`generate_trials` and before advancing the iterator.

        Args:
            trial_id: Zero-based index of the trial (matches the enumeration
                order of :meth:`generate_trials`).
            metrics: Metric name -> value mapping.  The value for
                ``self.metric`` is used as the objective.
        """
        value = metrics.get(self.metric, 0.0)
        self._results[trial_id] = value

    def total_trials(self) -> int:
        """Return the configured trial budget."""
        return self.n_trials
