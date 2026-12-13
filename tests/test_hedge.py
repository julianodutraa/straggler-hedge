import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hedge import (HindsightOracle, MixtureRuntimeModel, ModelHedge, Scenario,  # noqa: E402
                   SizeNormalizedHeuristic, SparkHeuristic, make_stage, no_speculation, simulate)
from hedge.sim import Stage, View  # noqa: E402


def synthetic(n=20000, seed=0, a=3.0, b=0.9, delta=1.8, s0=0.25, s1=0.45, pi=0.05):
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(0, 0.8, n))
    z = rng.random(n) < pi
    y = a + b * np.log(x) + np.where(z, delta + s1 * rng.standard_normal(n), s0 * rng.standard_normal(n))
    return x, np.exp(y)


@pytest.fixture(scope="module")
def model():
    x, t = synthetic()
    return MixtureRuntimeModel.fit(x, t)


def test_em_recovers_parameters(model):
    assert model.a == pytest.approx(3.0, abs=0.02)
    assert model.b == pytest.approx(0.9, abs=0.02)
    assert model.delta == pytest.approx(1.8, abs=0.08)
    assert model.s0 == pytest.approx(0.25, abs=0.02)
    assert model.pi == pytest.approx(0.05, abs=0.01)


def test_posterior_slow_is_monotone_in_elapsed(model):
    t = np.linspace(5, 400, 50)
    p = model.posterior_slow(np.ones_like(t), t)
    assert np.all((p >= 0) & (p <= 1))
    assert np.all(np.diff(p) >= -1e-12)
    assert p[0] < 0.06 and p[-1] > 0.99


def test_residual_samples_nonnegative_and_match_truncated_mean(model):
    rng = np.random.default_rng(1)
    R = model.sample_residual([1.0], [30.0], rng, 200000)
    assert R.min() >= 0
    # Reference by rejection sampling from the fitted mixture.
    x = np.ones(2_000_000)
    z = rng.random(len(x)) < model.pi
    y = model.mu(x) + np.where(z, model.delta + model.s1 * rng.standard_normal(len(x)),
                               model.s0 * rng.standard_normal(len(x)))
    T = np.exp(y)
    ref = (T[T > 30.0] - 30.0).mean()
    assert R.mean() == pytest.approx(ref, rel=0.03)


def test_stratified_estimator_is_deterministic_and_agrees_with_mc(model):
    sizes, el = np.array([1.0, 2.0, 0.5]), np.array([30.0, 60.0, 25.0])
    g1, c1 = model.hedge_value(sizes, el, 3.0, np.random.default_rng(1), 512)
    g2, c2 = model.hedge_value(sizes, el, 3.0, np.random.default_rng(99), 512)
    assert np.array_equal(g1, g2) and np.array_equal(c1, c2)
    gm, cm = model.hedge_value(sizes, el, 3.0, np.random.default_rng(5), 200000, estimator="mc")
    assert np.allclose(g1, gm, rtol=0.05, atol=0.2)
    assert np.allclose(c1, cm, rtol=0.05, atol=0.2)


def test_mc_estimator_is_noisy_at_policy_sample_size(model):
    # The bug documented in the README: fresh draws on every check give a
    # different answer for the same (x, t).
    vals = [model.hedge_value([4.0], [90.0], 3.0, np.random.default_rng(s), 128, horizon=[100.0],
                              estimator="mc")[0][0] for s in range(40)]
    assert np.std(vals) / np.mean(vals) > 0.15


def test_horizon_gain_never_exceeds_task_gain(model):
    sizes = np.exp(np.linspace(-1, 1.5, 20))
    el = np.full(20, 40.0)
    g_task, _ = model.hedge_value(sizes, el, 3.0, n_samples=256)
    g_mk, _ = model.hedge_value(sizes, el, 3.0, n_samples=256, horizon=np.full(20, 60.0))
    assert np.all(g_mk <= g_task + 1e-9)
    assert np.all(g_mk >= -1e-9)


def _stage(orig, copy, sizes=None):
    orig = np.asarray(orig, float)
    sizes = np.ones_like(orig) if sizes is None else np.asarray(sizes, float)
    return Stage(sizes, orig, np.asarray(copy, float), np.zeros(len(orig), bool), np.ones(len(orig)))


def test_no_speculation_is_identity():
    st = make_stage(Scenario("s"), np.random.default_rng(3))
    r = simulate(st, no_speculation)
    assert r.makespan == pytest.approx(st.orig.max())
    assert r.overhead == pytest.approx(0.0)
    assert r.n_copies == 0


def test_completion_never_later_than_original_and_accounting():
    st = _stage([10, 10, 10, 100], [5, 5, 5, 5])
    r = simulate(st, SparkHeuristic(1.5), dt=1.0, overhead=2.0)
    assert np.all(r.completion <= st.orig + 1e-9)
    # Task 3 is copied at the first check after 15 s (75% done at 10 s, 1.5 x 10).
    assert r.spec_times[3] == pytest.approx(16.0)
    assert r.completion[3] == pytest.approx(16.0 + 2.0 + 5.0)
    assert r.compute == pytest.approx(30 + 23 + (23 - 16))
    assert r.n_copies_won == 1


def test_spark_waits_for_quantile():
    view = View(t=50.0, sizes=np.ones(4), running=np.array([True, True, True, False]),
                done_runtimes=np.array([10.0]), done_sizes=np.array([1.0]), n_tasks=4)
    assert not SparkHeuristic(1.5)(view, None).any()


def test_size_normalized_spares_large_partition():
    view = View(t=40.0, sizes=np.array([1, 1, 1, 1, 1, 1, 1, 4.0]),
                running=np.array([False] * 6 + [True, True]),
                done_runtimes=np.full(6, 10.0), done_sizes=np.ones(6), n_tasks=8)
    spark = SparkHeuristic(1.5)(view, None)
    norm = SizeNormalizedHeuristic(1.0, 1.5)(view, None)
    assert spark[6] and spark[7]
    assert norm[6] and not norm[7]


def test_leave_one_out_horizon(model):
    view = View(t=5.0, sizes=np.array([1.0, 2.0, 8.0]), running=np.array([True, True, True]),
                done_runtimes=np.array([]), done_sizes=np.array([]), n_tasks=3)
    h = ModelHedge(model, objective="makespan").horizon(view)
    q = np.exp(model.mu(view.sizes) + 1.6449 * model.s0)
    assert h[2] == pytest.approx(q[1])
    assert h[0] == pytest.approx(q[2]) and h[1] == pytest.approx(q[2])


def test_oracle_copies_only_winners_and_beats_no_speculation():
    st = make_stage(Scenario("s"), np.random.default_rng(11))
    r = simulate(st, HindsightOracle(st))
    assert r.n_copies == r.n_copies_won
    assert r.makespan <= st.orig.max()


def test_model_hedge_cuts_makespan_on_stragglers(model):
    sc = Scenario("s", base_seconds=np.exp(3.0), size_exponent=0.9)
    st = make_stage(sc, np.random.default_rng(21))
    r = simulate(st, ModelHedge(model, 1.0, objective="makespan"))
    assert r.makespan < 0.6 * st.orig.max()


def test_quick_eval_runs_and_respects_budget(tmp_path):
    out = tmp_path / "q.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "eval", "run_eval.py"), "--quick", "--out", str(out)],
                   check=True, capture_output=True)
    res = json.loads(out.read_text())
    rows = {(r["scenario"], r["split"], r["family"], r["param"]): r for r in res["rows"]}
    for s in res["selection"]:
        if s["param"] is not None:
            tune = rows[(s["scenario"], "tune", s["family"], s["param"])]
            assert tune["mean_overhead"] <= s["budget"] + 1e-9


def test_committed_results_support_readme_claims():
    res = json.load(open(os.path.join(ROOT, "eval", "results.json")))
    sel = {(r["scenario"], r["family"], r["budget"]): r for r in res["selection"]}
    skew = lambda f: sel[("observed_skew", f, 0.05)]["test_mean_makespan"]  # noqa: E731
    # On skewed stages the "fix" for Spark's wasted copies loses tail latency.
    assert skew("size_normalized") > skew("spark")
    assert skew("model_task") > skew("spark")
    paired = json.load(open(os.path.join(ROOT, "eval", "paired.json")))
    p = {(r["scenario"], r["a"]): r for r in paired}
    assert p[("node_stragglers", "model_makespan")]["ci95"][0] < 0 < p[("node_stragglers", "model_makespan")]["ci95"][1]
    assert p[("straggler_shift", "model_makespan")]["ci95"][1] < 0
    assert p[("observed_skew", "model_makespan")]["ci95"][0] > 0
