"""Full benchmark: tune every policy family on tuning stages, report on held out test stages.

Usage:  python eval/run_eval.py            (writes eval/results.json)
        python eval/run_eval.py --quick    (smaller run for smoke testing)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hedge import (HindsightOracle, MixtureRuntimeModel, ModelHedge, Scenario,  # noqa: E402
                   SizeNormalizedHeuristic, SparkHeuristic, make_stage, no_speculation, simulate)

OVERHEAD = 3.0
DT = 2.0
SCENARIOS = {
    "node_stragglers": dict(train=Scenario("node_stragglers"), test=Scenario("node_stragglers")),
    "observed_skew": dict(train=Scenario("observed_skew", size_sigma=1.1),
                          test=Scenario("observed_skew", size_sigma=1.1)),
    "hidden_skew": dict(train=Scenario("hidden_skew", pi_hidden=0.04),
                        test=Scenario("hidden_skew", pi_hidden=0.04)),
    "straggler_shift": dict(train=Scenario("straggler_shift"),
                            test=Scenario("straggler_shift", pi_slow=0.12)),
}
MULTIPLIERS = [1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
LAMBDAS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
BUDGETS = [0.0, 0.05, 0.15]


def configs():
    out = [("none", None), ("oracle", None)]
    out += [("spark", m) for m in MULTIPLIERS]
    out += [("size_normalized", m) for m in MULTIPLIERS]
    out += [("model_task", l) for l in LAMBDAS]
    out += [("model_makespan", l) for l in LAMBDAS]
    return out


def stages(sc, seed, n):
    return [make_stage(sc, np.random.default_rng([seed, i])) for i in range(n)]


def fit_model(sc, seed, n_hist):
    hist = stages(sc, seed, n_hist)
    return MixtureRuntimeModel.fit(np.concatenate([s.sizes for s in hist]),
                                   np.concatenate([s.orig for s in hist]))


def build(family, param, model, stage):
    if family == "none":
        return no_speculation
    if family == "oracle":
        return HindsightOracle(stage, OVERHEAD)
    if family == "spark":
        return SparkHeuristic(param)
    if family == "size_normalized":
        return SizeNormalizedHeuristic(model.b, param)
    if family == "model_task":
        return ModelHedge(model, param, OVERHEAD, n_samples=128, objective="task")
    if family == "model_makespan":
        return ModelHedge(model, param, OVERHEAD, n_samples=128, objective="makespan")
    raise ValueError(family)


def run_one(job):
    scen, split, family, param, sc, seed, n, model = job
    rows = []
    for i, st in enumerate(stages(sc, seed, n)):
        r = simulate(st, build(family, param, model, st), DT, OVERHEAD, np.random.default_rng([seed, i, 7]))
        rows.append((r.makespan, r.overhead, r.n_copies, r.n_copies_won,
                     r.baseline_makespan))
    a = np.array(rows)
    return dict(scenario=scen, split=split, family=family, param=param,
                mean_makespan=float(a[:, 0].mean()), p95_makespan=float(np.quantile(a[:, 0], 0.95)),
                mean_overhead=float(a[:, 1].mean()), copies=float(a[:, 2].mean()),
                copies_won=float(a[:, 3].mean()),
                makespan_vs_none=float((a[:, 0] / a[:, 4]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results.json"))
    args = ap.parse_args()
    n_hist, n_tune, n_test = (10, 10, 20) if args.quick else (40, 60, 150)
    t0 = time.time()
    models, jobs = {}, []
    for k, (scen, d) in enumerate(SCENARIOS.items()):
        m = fit_model(d["train"], 100 + k, n_hist)
        models[scen] = m
        for family, param in configs():
            # Tuning stages come from the training distribution (before any shift).
            jobs.append((scen, "tune", family, param, d["train"], 200 + k, n_tune, m))
            jobs.append((scen, "test", family, param, d["test"], 300 + k, n_test, m))
    with Pool(min(8, os.cpu_count() or 1)) as pool:
        rows = pool.map(run_one, jobs)

    selection = []
    for scen in SCENARIOS:
        for family in ["spark", "size_normalized", "model_task", "model_makespan"]:
            tune = [r for r in rows if r["scenario"] == scen and r["split"] == "tune" and r["family"] == family]
            for B in BUDGETS:
                ok = [r for r in tune if r["mean_overhead"] <= B]
                if not ok:
                    selection.append(dict(scenario=scen, family=family, budget=B, param=None))
                    continue
                best = min(ok, key=lambda r: r["mean_makespan"])
                test = next(r for r in rows if r["scenario"] == scen and r["split"] == "test"
                            and r["family"] == family and r["param"] == best["param"])
                selection.append(dict(scenario=scen, family=family, budget=B, param=best["param"],
                                      tune_overhead=best["mean_overhead"],
                                      test_mean_makespan=test["mean_makespan"],
                                      test_p95_makespan=test["p95_makespan"],
                                      test_overhead=test["mean_overhead"],
                                      test_copies=test["copies"], test_copies_won=test["copies_won"]))
    out = dict(
        settings=dict(n_hist_stages=n_hist, n_tune_stages=n_tune, n_test_stages=n_test,
                      tasks_per_stage=200, overhead_s=OVERHEAD, check_interval_s=DT,
                      multipliers=MULTIPLIERS, lambdas=LAMBDAS, budgets=BUDGETS),
        models={k: {f: round(getattr(m, f), 4) for f in ("a", "b", "delta", "s0", "s1", "pi")}
                for k, m in models.items()},
        rows=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
        selection=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in selection],
    )
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")
    print_summary(out)


def print_summary(out):
    sel = out["selection"]
    base = {(r["scenario"]): r for r in out["rows"] if r["split"] == "test" and r["family"] == "none"}
    orc = {(r["scenario"]): r for r in out["rows"] if r["split"] == "test" and r["family"] == "oracle"}
    dflt = {(r["scenario"]): r for r in out["rows"] if r["split"] == "test" and r["family"] == "spark" and r["param"] == 1.5}
    for scen in base:
        print(f"\n== {scen}  (test stages; makespan in s, overhead = extra slot seconds)")
        print(f"  no speculation        mean {base[scen]['mean_makespan']:7.1f}  p95 {base[scen]['p95_makespan']:7.1f}")
        d = dflt[scen]
        print(f"  spark default 1.5     mean {d['mean_makespan']:7.1f}  p95 {d['p95_makespan']:7.1f}  ovh {100*d['mean_overhead']:+6.1f}%")
        print(f"  hindsight oracle      mean {orc[scen]['mean_makespan']:7.1f}  p95 {orc[scen]['p95_makespan']:7.1f}  ovh {100*orc[scen]['mean_overhead']:+6.1f}%")
        for B in out["settings"]["budgets"]:
            for r in [r for r in sel if r["scenario"] == scen and r["budget"] == B]:
                if r["param"] is None:
                    print(f"  budget {100*B:4.0f}% {r['family']:16s} no feasible setting on tuning stages")
                    continue
                print(f"  budget {100*B:4.0f}% {r['family']:16s} param {r['param']:<5} mean {r['test_mean_makespan']:7.1f}  "
                      f"p95 {r['test_p95_makespan']:7.1f}  ovh {100*r['test_overhead']:+6.1f}%  "
                      f"copies {r['test_copies']:5.1f} won {r['test_copies_won']:4.1f}")


if __name__ == "__main__":
    main()
