"""Evaluate the brightness-constrained WFR interpolation on the held-out test set against the baselines.

Every method gets the two neighbouring spectra and the hidden spectrum's brightness F.
  Linear, Geometric        bin-wise means of the normalized spectra, rescaled to F
  "OT"                     Ramirez et al. 2024 (10 Sinkhorn iterations, reg 5e-7), rescaled to F
  Exact W2                 the same barycenter run to convergence (quantile averaging), rescaled to F
  Fisher-Rao (WFR, ell=0)  constrained WFR without transport
  WFR, rescaled            unconstrained WFR geodesic at alpha, rescaled to F afterwards
  WFR, constrained (ours)  brightness imposed at alpha inside the least-action problem
ell from results/params.json (fit.py). Score: Eq. 4 (%), 3000-10000 A, type-balanced.

    python evaluation.py [--split heldout|dev] [--workers N]
writes results/table_<split>.csv and .tex (and the per-test errors under data.OUT/).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import data
import fit

sys.path.insert(0, str(data.REPO / "replicate_paper_results"))
from otrep.barycenter import cost_matrix  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402

NAMES = {"linear": "Linear", "geometric": "Geometric", "ot": '"OT" (Ramirez et al. 2024)', "w2": "Exact W2",
         "fr": r"Fisher--Rao (WFR, $\ell=0$)", "wfr_rescaled": "WFR, rescaled after",
         "wfr": "WFR, brightness constrained (ours)"}


def baselines(m, row, M):
    a, b = (m["flux"][i] / m["flux"][i].sum() for i in (row.i, row.k))
    w = m["wave"]
    edges = np.r_[w[0] - (w[1] - w[0]) / 2, (w[1:] + w[:-1]) / 2, w[-1] + (w[-1] - w[-2]) / 2]
    return {"linear": (1 - row.alpha) * a + row.alpha * b,
            "geometric": a ** (1 - row.alpha) * b ** row.alpha,
            "ot": interpolate(a, b, row.alpha, method="ot", M=M, solver="paper", backend="numpy")[0][0],
            "w2": interpolate(a, b, row.alpha, method="ot", solver="exact", edges=edges)[0][0]}


def _evaluate(args):
    row, ell = args
    m = fit.MODELS[row.model]
    truth = m["flux"][row.j]
    out = {k: v * truth.sum() / v.sum() for k, v in baselines(m, row, cost_matrix(m["wave"])).items()}
    out["fr"] = fit.predict(row, 0.0)[0]
    out["wfr_rescaled"] = fit.predict(row, ell, constrained=False)[0]
    out["wfr"], info = fit.predict(row, ell)
    return [dict(model=row.model, type=row.type, i=row.i, j=row.j, k=row.k, alpha=row.alpha, gap=row.gap,
                 method=k, eps=data.eps(truth, v), converged=info["converged"]) for k, v in out.items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="heldout", choices=["heldout", "dev"])
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    p.add_argument("--limit", type=int, help="random subset of tests (quick check)")
    args = p.parse_args()
    ell = json.load(open(fit.RESULTS / "params.json"))["ell_kms"]
    fit.MODELS = data.load()
    tests = data.tests(fit.MODELS, args.split)
    if args.limit:
        tests = tests.sample(args.limit, random_state=0)
    with Pool(args.workers) as pool:
        res = pd.DataFrame([r for rows in pool.map(_evaluate, [(row, ell) for row in data.records(tests)])
                            for r in rows])

    tab = data.table(res)
    tab.index = [NAMES[k] for k in tab.index]
    data.OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(data.OUT / f"tests_{args.split}.csv", index=False)
    tab.round(2).to_csv(fit.RESULTS / f"table_{args.split}.csv")
    tab[["II", "Ia", "all"]].to_latex(fit.RESULTS / f"table_{args.split}.tex", float_format="%.2f")
    n = res[res.method == "wfr"]
    print(f"{args.split}: {len(tests)} tests ({(n.type == 'II').sum()} II, {(n.type == 'Ia').sum()} Ia), "
          f"ell = {ell:g} km/s, WFR not converged: {int((~n.converged).sum())}")
    print("Eq. 4 error (%), 3000-10000 A, type-balanced, brightness given\n" + tab.round(2).to_string())


if __name__ == "__main__":
    main()
