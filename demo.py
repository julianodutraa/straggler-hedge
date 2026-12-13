"""Run one skewed stage and print every speculation decision the model makes.

Usage: python demo.py
"""
import numpy as np

from hedge import MixtureRuntimeModel, ModelHedge, Scenario, SparkHeuristic, make_stage, simulate
from hedge.sim import View

sc = Scenario("observed_skew", size_sigma=1.1)
hist = [make_stage(sc, np.random.default_rng([7, i])) for i in range(40)]
model = MixtureRuntimeModel.fit(np.concatenate([s.sizes for s in hist]),
                                np.concatenate([s.orig for s in hist]))
print("fitted runtime model (log T = a + b log x + delta Z + eps):")
print(f"  a={model.a:.3f} b={model.b:.3f} delta={model.delta:.3f} (slowdown x{np.exp(model.delta):.1f}) "
      f"s0={model.s0:.3f} s1={model.s1:.3f} pi={model.pi:.3f}  EM iterations={model.n_iter}")

stage = make_stage(sc, np.random.default_rng([7, 999]))
log = []


class Traced(ModelHedge):
    def __call__(self, view: View, rng):
        out = super().__call__(view, rng)
        for i in np.flatnonzero(out):
            p = float(self.model.posterior_slow(view.sizes[i:i + 1], [view.t])[0])
            g, c = self.model.hedge_value(view.sizes[i:i + 1], [view.t], self.overhead,
                                          n_samples=self.n_samples,
                                          horizon=self.horizon(view)[i:i + 1])
            log.append((view.t, i, view.sizes[i], p, g[0], c[0]))
        return out


pol = Traced(model, lam=0.75, objective="makespan")
r = simulate(stage, pol, rng=np.random.default_rng(1))
s = simulate(stage, SparkHeuristic(1.5), rng=np.random.default_rng(1))
print(f"\nstage of {len(stage.sizes)} tasks, {int(stage.orig_slow.sum())} originals on slow nodes")
print(f"{'t(s)':>6} {'task':>5} {'size':>6} {'P(slow)':>8} {'gain(s)':>8} {'cost(s)':>8}  outcome")
for t, i, x, p, g, c in log[:12]:
    won = r.completion[i] < stage.orig[i]
    truth = "slow node" if stage.orig_slow[i] else "normal"
    print(f"{t:6.0f} {i:5d} {x:6.2f} {p:8.3f} {g:8.1f} {c:8.1f}  copy {'won' if won else 'lost'} ({truth})")
if len(log) > 12:
    print(f"   ... {len(log) - 12} more copies")
print(f"\nmodel (makespan objective, lambda 0.75): makespan {r.makespan:6.1f}s  overhead {100 * r.overhead:+.1f}%  "
      f"copies {r.n_copies} won {r.n_copies_won}")
print(f"spark default (1.5 x median, 75%):        makespan {s.makespan:6.1f}s  overhead {100 * s.overhead:+.1f}%  "
      f"copies {s.n_copies} won {s.n_copies_won}")
print(f"no speculation:                           makespan {stage.orig.max():6.1f}s")
