"""Paired comparison on the held out test stages, with bootstrap intervals.

Reads the configurations selected in eval/results.json at the 5% budget and
re-simulates them stage by stage (same seeds), so differences are paired.
Usage: python eval/paired.py   (writes eval/paired.json)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_eval import DT, OVERHEAD, SCENARIOS, build, fit_model, stages  # noqa: E402
from hedge import simulate  # noqa: E402

HERE = os.path.dirname(__file__)
PAIRS = [("model_makespan", "spark"), ("model_task", "spark"), ("size_normalized", "spark")]


def per_stage(scen_idx, scen, family, param, n_hist, n_test):
    d = SCENARIOS[scen]
    model = fit_model(d["train"], 100 + scen_idx, n_hist)
    seed = 300 + scen_idx
    out = []
    for i, st in enumerate(stages(d["test"], seed, n_test)):
        r = simulate(st, build(family, param, model, st), DT, OVERHEAD, np.random.default_rng([seed, i, 7]))
        out.append(r.makespan)
    return np.array(out)


def main():
    res = json.load(open(os.path.join(HERE, "results.json")))
    s = res["settings"]
    sel = {(r["scenario"], r["family"]): r["param"] for r in res["selection"] if r["budget"] == 0.05}
    rng = np.random.default_rng(20261213)
    out = []
    for k, scen in enumerate(SCENARIOS):
        cache = {}
        for a, b in PAIRS:
            for f in (a, b):
                if f not in cache:
                    cache[f] = per_stage(k, scen, f, sel[(scen, f)], s["n_hist_stages"], s["n_test_stages"])
            rel = cache[a] / cache[b] - 1.0
            boots = np.array([rel[rng.integers(0, len(rel), len(rel))].mean() for _ in range(4000)])
            row = dict(scenario=scen, a=a, a_param=sel[(scen, a)], b=b, b_param=sel[(scen, b)],
                       mean_rel_diff=round(float(rel.mean()), 4),
                       ci95=[round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
                       a_wins=int((rel < -1e-9).sum()), b_wins=int((rel > 1e-9).sum()), ties=int((np.abs(rel) <= 1e-9).sum()))
            out.append(row)
            print(f"{scen:16s} {a:16s} vs {b:6s}: {100*row['mean_rel_diff']:+6.2f}% makespan "
                  f"[{100*row['ci95'][0]:+.2f}, {100*row['ci95'][1]:+.2f}]  wins {row['a_wins']}/{row['b_wins']}/{row['ties']}")
    json.dump(out, open(os.path.join(HERE, "paired.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
