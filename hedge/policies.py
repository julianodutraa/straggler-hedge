"""Speculation policies. Each policy is a callable (view, rng) -> boolean mask."""
from __future__ import annotations

import numpy as np

from .model import MixtureRuntimeModel


def no_speculation(view, rng):
    return np.zeros(view.n_tasks, dtype=bool)


class SparkHeuristic:
    """Spark style rule: once `quantile` of tasks finished, copy any task
    running longer than `multiplier` times the median finished runtime."""

    def __init__(self, multiplier: float = 1.5, quantile: float = 0.75):
        self.multiplier = multiplier
        self.quantile = quantile

    def __call__(self, view, rng):
        out = np.zeros(view.n_tasks, dtype=bool)
        if len(view.done_runtimes) < self.quantile * view.n_tasks:
            return out
        thr = self.multiplier * np.median(view.done_runtimes)
        return view.running & (view.t > thr)


class SizeNormalizedHeuristic:
    """Same gating as Spark, but compares runtime per unit of work, where work
    is size**b with b the slope fitted on history. Needs only input sizes."""

    def __init__(self, b: float, multiplier: float = 1.5, quantile: float = 0.75):
        self.b = b
        self.multiplier = multiplier
        self.quantile = quantile

    def __call__(self, view, rng):
        out = np.zeros(view.n_tasks, dtype=bool)
        if len(view.done_runtimes) < self.quantile * view.n_tasks:
            return out
        work_done = view.done_sizes ** self.b
        rate = np.median(view.done_runtimes / work_done)
        thr = self.multiplier * rate * view.sizes ** self.b
        return view.running & (view.t > thr)


class ModelHedge:
    """Decision theoretic rule from the fitted mixture model.

    Launch a copy when the expected gain exceeds `lam` times the expected slot
    seconds the copy consumes:  gain(t) > lam * cost(t). No quantile gating:
    the model can act before the stage is 75% done.

    objective="task": gain is completion time saved on the task itself. A task
    becomes a candidate once its elapsed time exceeds the median runtime of a
    fast attempt of its size.

    objective="makespan": gain only counts time saved beyond a horizon M_i, the
    latest finish the *other* tasks are projected to reach (completed tasks at
    their completion time, running tasks at the 95th percentile of a fast
    attempt of their size, never earlier than now). Every running task is a
    candidate from the first check, so the rule can hedge the largest
    partitions blindly when their size alone makes them critical.
    """

    def __init__(self, model: MixtureRuntimeModel, lam: float = 1.0, overhead: float = 3.0,
                 n_samples: int = 256, objective: str = "task", estimator: str = "stratified"):
        if objective not in ("task", "makespan"):
            raise ValueError(objective)
        self.model = model
        self.lam = lam
        self.overhead = overhead
        self.n_samples = n_samples
        self.objective = objective
        self.estimator = estimator

    def horizon(self, view):
        """Leave one out projected makespan for every task."""
        m = self.model
        q = np.exp(m.mu(view.sizes) + 1.6449 * m.s0)
        proj = np.where(view.running, np.maximum(q, view.t), -np.inf)
        done_max = view.done_runtimes.max() if len(view.done_runtimes) else 0.0
        order = np.argsort(proj)
        top1, top2 = proj[order[-1]], proj[order[-2]] if len(proj) > 1 else -np.inf
        loo = np.where(np.arange(len(proj)) == order[-1], top2, top1)
        # Speculated tasks are not in `running`; their projection is unknown to
        # the view, so they are conservatively ignored here.
        return np.maximum(np.maximum(loo, done_max), view.t)

    def __call__(self, view, rng):
        out = np.zeros(view.n_tasks, dtype=bool)
        if self.objective == "task":
            med_fast = np.exp(self.model.mu(view.sizes))
            cand = np.flatnonzero(view.running & (view.t > med_fast))
            horizon = None
        else:
            cand = np.flatnonzero(view.running)
            horizon = self.horizon(view)[cand] if len(cand) else None
        if len(cand) == 0:
            return out
        el = np.full(len(cand), view.t)
        gain, cost = self.model.hedge_value(view.sizes[cand], el, self.overhead, rng,
                                            self.n_samples, horizon=horizon,
                                            estimator=self.estimator)
        out[cand] = gain > self.lam * cost
        return out


class HindsightOracle:
    """Clairvoyant reference: at the first check, copy exactly the tasks whose
    copy would finish earlier. Not implementable; a lower bound on makespan."""

    def __init__(self, stage, overhead: float = 3.0):
        self.stage = stage
        self.overhead = overhead

    def __call__(self, view, rng):
        s = self.stage
        return view.running & (view.t + self.overhead + s.copy < s.orig)
