"""Runtime model for batch tasks: a two component mixture of log linear regressions.

Each task attempt runtime T for a task of input size x is modelled as

    log T = a + b * log x + delta * Z + eps,   Z ~ Bernoulli(pi),
    eps ~ N(0, s0^2) if Z = 0,   eps ~ N(0, s1^2) if Z = 1.

Z = 1 is the "slow attempt" component (a straggling node, a noisy neighbour,
a cold cache). The model is fitted by EM on historical runs without labels.
Given an attempt that has been running for t seconds, the model gives the
posterior probability that it is a slow attempt and the distribution of its
residual life, which is what a speculation policy needs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri


@dataclass
class MixtureRuntimeModel:
    a: float = 0.0
    b: float = 1.0
    delta: float = 1.0
    s0: float = 0.3
    s1: float = 0.6
    pi: float = 0.05
    n_iter: int = 0
    loglik: float = float("nan")

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, sizes, runtimes, n_iter: int = 200, tol: float = 1e-8) -> "MixtureRuntimeModel":
        x = np.log(np.asarray(sizes, dtype=float))
        y = np.log(np.asarray(runtimes, dtype=float))
        n = len(y)
        # Initialise from ordinary least squares and the upper tail of residuals.
        X = np.column_stack([np.ones(n), x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        cut = np.quantile(res, 0.9)
        r = (res > cut).astype(float) * 0.9 + 0.05
        a, b = coef
        delta = max(float(res[res > cut].mean() - res[res <= cut].mean()), 0.5)
        s0 = s1 = float(res.std())
        pi = 0.1
        prev = -np.inf
        it = 0
        for it in range(1, n_iter + 1):
            # M step: weighted least squares on stacked rows.
            w0 = (1 - r) / s0**2
            w1 = r / s1**2
            A = np.vstack([np.column_stack([np.ones(n), x, np.zeros(n)]),
                           np.column_stack([np.ones(n), x, np.ones(n)])])
            t = np.concatenate([y, y])
            w = np.concatenate([w0, w1])
            sw = np.sqrt(w)
            a, b, delta = np.linalg.lstsq(A * sw[:, None], t * sw, rcond=None)[0]
            mu0 = a + b * x
            mu1 = mu0 + delta
            s0 = float(np.sqrt(np.sum((1 - r) * (y - mu0) ** 2) / max(np.sum(1 - r), 1e-9)))
            s1 = float(np.sqrt(np.sum(r * (y - mu1) ** 2) / max(np.sum(r), 1e-9)))
            s0 = max(s0, 1e-3)
            s1 = max(s1, 1e-3)
            pi = float(np.clip(r.mean(), 1e-4, 0.5))
            # E step.
            l0 = np.log(1 - pi) - np.log(s0) - 0.5 * ((y - mu0) / s0) ** 2
            l1 = np.log(pi) - np.log(s1) - 0.5 * ((y - mu1) / s1) ** 2
            m = np.maximum(l0, l1)
            ll = float(np.sum(m + np.log(np.exp(l0 - m) + np.exp(l1 - m))) - 0.5 * n * np.log(2 * np.pi))
            r = np.exp(l1 - m) / (np.exp(l0 - m) + np.exp(l1 - m))
            if ll - prev < tol * abs(ll):
                prev = ll
                break
            prev = ll
        # Identifiability: the slow component is the one with the larger mean.
        if delta < 0:
            a, delta = a + delta, -delta
            s0, s1 = s1, s0
            pi = 1 - pi
        return cls(float(a), float(b), float(delta), s0, s1, pi, it, prev)

    # ------------------------------------------------------------ inference
    def mu(self, sizes):
        return self.a + self.b * np.log(np.asarray(sizes, dtype=float))

    def posterior_slow(self, sizes, elapsed):
        """P(Z = 1 | T > elapsed, x): the attempt has survived this long."""
        mu0 = self.mu(sizes)
        lt = np.log(np.maximum(np.asarray(elapsed, dtype=float), 1e-9))
        S0 = 1 - ndtr((lt - mu0) / self.s0)
        S1 = 1 - ndtr((lt - mu0 - self.delta) / self.s1)
        num = self.pi * S1
        den = num + (1 - self.pi) * S0
        return np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)

    def sample_residual(self, sizes, elapsed, rng, n_samples: int):
        """Samples of R = T - t given T > t, shape (n_tasks, n_samples)."""
        sizes = np.atleast_1d(np.asarray(sizes, dtype=float))
        elapsed = np.atleast_1d(np.asarray(elapsed, dtype=float))
        mu0 = self.mu(sizes)[:, None]
        lt = np.log(np.maximum(elapsed, 1e-9))[:, None]
        p1 = self.posterior_slow(sizes, elapsed)[:, None]
        z = rng.random((len(sizes), n_samples)) < p1
        mu = np.where(z, mu0 + self.delta, mu0)
        s = np.where(z, self.s1, self.s0)
        lo = ndtr((lt - mu) / s)
        u = lo + (1 - lo) * rng.random((len(sizes), n_samples))
        u = np.clip(u, 1e-12, 1 - 1e-12)
        logT = mu + s * ndtri(u)
        return np.maximum(np.exp(logT) - elapsed[:, None], 0.0)

    def sample_fresh(self, sizes, rng, n_samples: int):
        """Samples of a fresh attempt runtime T' on a new node, shape (n_tasks, n_samples)."""
        sizes = np.atleast_1d(np.asarray(sizes, dtype=float))
        mu0 = self.mu(sizes)[:, None]
        z = rng.random((len(sizes), n_samples)) < self.pi
        mu = np.where(z, mu0 + self.delta, mu0)
        s = np.where(z, self.s1, self.s0)
        return np.exp(mu + s * rng.standard_normal((len(sizes), n_samples)))

    def hedge_value(self, sizes, elapsed, overhead, rng=None, n_samples: int = 256, horizon=None,
                    estimator: str = "stratified"):
        """Expected gain and expected extra compute of launching a copy now.

        Without a horizon (per task objective):
            gain = E[R] - E[min(R, c + T')]
        With a horizon M (makespan objective: only time past M matters):
            gain = E[(t + R - M)+] - E[(t + min(R, c + T') - M)+]
        In both cases
            cost = E[min(R, c + T')]   (slot seconds the copy occupies)

        estimator="stratified" (default) conditions on the mixture component of
        both the running attempt and the copy and integrates each of the four
        combinations on a fixed stratified grid, weighting by the exact
        posterior. The result is a deterministic function of (x, t): repeated
        checks of the same task cannot fire on sampling noise.
        estimator="mc" is plain Monte Carlo with fresh draws from `rng` on every
        call; kept only to reproduce the noisy decision bug in the README.
        """
        if estimator == "mc":
            R = self.sample_residual(sizes, elapsed, rng, n_samples)
            C = overhead + self.sample_fresh(sizes, rng, n_samples)
            return self._gain_cost(R, C, elapsed, horizon, None)
        sizes = np.atleast_1d(np.asarray(sizes, dtype=float))
        el = np.atleast_1d(np.asarray(elapsed, dtype=float))
        mu0 = self.mu(sizes)[:, None]
        lt = np.log(np.maximum(el, 1e-9))[:, None]
        p1 = self.posterior_slow(sizes, el)
        u = (np.arange(n_samples) + 0.5) / n_samples
        v = u[np.random.default_rng(0).permutation(n_samples)]
        comps = [(mu0, self.s0), (mu0 + self.delta, self.s1)]
        Rk = []
        for mu, s in comps:
            lo = ndtr((lt - mu) / s)
            uu = np.clip(lo + (1 - lo) * u, 1e-12, 1 - 1e-12)
            Rk.append(np.maximum(np.exp(mu + s * ndtri(uu)) - el[:, None], 0.0))
        Ck = [overhead + np.exp(mu + s * ndtri(v)) for mu, s in comps]
        wR = [1 - p1, p1]
        wC = [1 - self.pi, self.pi]
        gain = np.zeros(len(sizes))
        cost = np.zeros(len(sizes))
        for j in range(2):
            for k in range(2):
                g, c = self._gain_cost(Rk[j], Ck[k], el, horizon, None)
                w = wR[j] * wC[k]
                gain += w * g
                cost += w * c
        return gain, cost

    @staticmethod
    def _gain_cost(R, C, elapsed, horizon, _):
        m = np.minimum(R, C)
        if horizon is None:
            gain = R.mean(axis=1) - m.mean(axis=1)
        else:
            el = np.atleast_1d(np.asarray(elapsed, dtype=float))[:, None]
            H = np.atleast_1d(np.asarray(horizon, dtype=float))[:, None]
            gain = (np.maximum(el + R - H, 0).mean(axis=1)
                    - np.maximum(el + m - H, 0).mean(axis=1))
        return gain, m.mean(axis=1)
