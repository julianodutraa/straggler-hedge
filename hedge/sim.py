"""Discrete time simulator of one batch stage with speculative execution.

All tasks of a stage start at t = 0 on their own slot (the stage is no wider
than the executor pool). Every `dt` seconds the policy sees the running tasks
and may launch at most one speculative copy per task, as Spark does. A copy
pays a fixed launch overhead and then runs a fresh attempt drawn on another
node. The task completes at the earlier of the two attempts; the loser is
killed. Fresh attempt runtimes are pre drawn per task so every policy sees the
same randomness (common random numbers), which makes policy comparisons
paired rather than noisy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    size_sigma: float = 0.4        # spread of log input size (skew of partitions)
    pi_slow: float = 0.04          # probability an attempt lands on a slow node
    slow_lo: float = 3.0           # slowdown factor range of a slow node
    slow_hi: float = 12.0
    pi_hidden: float = 0.0         # probability a task is intrinsically heavy (unobserved)
    hidden_lo: float = 3.0
    hidden_hi: float = 8.0
    base_seconds: float = 20.0
    size_exponent: float = 0.9
    noise_sigma: float = 0.25
    n_tasks: int = 200


@dataclass
class Stage:
    sizes: np.ndarray
    orig: np.ndarray          # runtime of the original attempt
    copy: np.ndarray          # runtime of a fresh attempt, if one is launched
    orig_slow: np.ndarray     # ground truth: original attempt landed on a slow node
    hidden: np.ndarray        # ground truth: intrinsic multiplier (1 = none)


def _attempt(sc: Scenario, sizes, hidden, rng):
    n = len(sizes)
    slow = rng.random(n) < sc.pi_slow
    factor = np.where(slow, rng.uniform(sc.slow_lo, sc.slow_hi, n), 1.0)
    eps = rng.normal(0.0, sc.noise_sigma, n)
    t = sc.base_seconds * sizes**sc.size_exponent * hidden * np.exp(eps) * factor
    return t, slow


def make_stage(sc: Scenario, rng) -> Stage:
    n = sc.n_tasks
    sizes = np.exp(rng.normal(0.0, sc.size_sigma, n))
    hidden = np.where(rng.random(n) < sc.pi_hidden, rng.uniform(sc.hidden_lo, sc.hidden_hi, n), 1.0)
    orig, slow = _attempt(sc, sizes, hidden, rng)
    copy, _ = _attempt(sc, sizes, hidden, rng)
    return Stage(sizes, orig, copy, slow, hidden)


@dataclass
class View:
    """What a policy may observe at time t."""
    t: float
    sizes: np.ndarray
    running: np.ndarray        # mask: running and not yet speculated
    done_runtimes: np.ndarray  # runtimes of tasks already completed
    done_sizes: np.ndarray     # input sizes of those completed tasks
    n_tasks: int


@dataclass
class Result:
    makespan: float
    compute: float
    baseline_compute: float
    baseline_makespan: float
    n_copies: int
    n_copies_won: int
    spec_times: np.ndarray = field(repr=False)
    completion: np.ndarray = field(repr=False)

    @property
    def overhead(self) -> float:
        return self.compute / self.baseline_compute - 1.0


def simulate(stage: Stage, policy, dt: float = 2.0, overhead: float = 3.0, rng=None) -> Result:
    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(stage.sizes)
    spec = np.full(n, np.inf)
    completion = stage.orig.copy()
    t = dt
    while t < completion.max():
        done = completion <= t
        running = (~done) & np.isinf(spec)
        if running.any():
            view = View(t, stage.sizes, running, completion[done], stage.sizes[done], n)
            launch = np.asarray(policy(view, rng), dtype=bool) & running
            if launch.any():
                spec[launch] = t
                completion[launch] = np.minimum(stage.orig[launch], t + overhead + stage.copy[launch])
        t += dt
    has_copy = np.isfinite(spec)
    copy_cost = np.where(has_copy, completion - np.where(has_copy, spec, 0.0), 0.0)
    won = has_copy & (completion < stage.orig)
    return Result(
        makespan=float(completion.max()),
        compute=float(completion.sum() + copy_cost.sum()),
        baseline_compute=float(stage.orig.sum()),
        baseline_makespan=float(stage.orig.max()),
        n_copies=int(has_copy.sum()),
        n_copies_won=int(won.sum()),
        spec_times=spec,
        completion=completion,
    )
