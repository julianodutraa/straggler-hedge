"""Ablation: plain Monte Carlo (fresh draws at every 2 s check) against the
stratified deterministic estimator, same model, same lambda, same test stages.
Usage: python eval/noise_ablation.py   (writes eval/noise_ablation.json)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_eval import DT, OVERHEAD, SCENARIOS, fit_model, stages  # noqa: E402
from hedge import ModelHedge, simulate  # noqa: E402

HERE = os.path.dirname(__file__)
N_TEST = 60


def main():
    out = []
    for k, scen in enumerate(SCENARIOS):
        if scen not in ("node_stragglers", "observed_skew"):
            continue
        model = fit_model(SCENARIOS[scen]["train"], 100 + k, 40)
        sts = stages(SCENARIOS[scen]["test"], 300 + k, N_TEST)
        for lam in (0.75, 1.5):
            for est, ns in (("mc", 128), ("stratified", 128)):
                rs = [simulate(st, ModelHedge(model, lam, OVERHEAD, ns, "makespan", est), DT, OVERHEAD,
                               np.random.default_rng([300 + k, i, 7])) for i, st in enumerate(sts)]
                row = dict(scenario=scen, lam=lam, estimator=est,
                           copies=round(float(np.mean([r.n_copies for r in rs])), 2),
                           copies_won=round(float(np.mean([r.n_copies_won for r in rs])), 2),
                           overhead=round(float(np.mean([r.overhead for r in rs])), 4),
                           mean_makespan=round(float(np.mean([r.makespan for r in rs])), 2))
                out.append(row)
                print(row)
    json.dump(out, open(os.path.join(HERE, "noise_ablation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
