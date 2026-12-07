"""Score the method and the baselines on the held-out (or dev) tests; every method is given f_a, f_b and F_t.

  Linear, rescaled           baselines.py
  "OT" (2024), rescaled      baselines.py (Ramirez et al. 2024: 10 Sinkhorn iterations at reg 5e-7)
  Geometric mean, rescaled   baselines.py
  Ours                       black-body g_phys, brightness-constrained least action (K = 16), delta from
                             results/params.json (fit.py)
Score: Eq. 4 (%), 3000-10000 A, mean over the tests of a model, then the models of a type, then both types equally.

    python evaluate.py [--split heldout|dev] [--workers N] [--limit N]
writes results/table_<split>.csv and .tex, and the per-test errors (and predictions) under data.SCRATCH/.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import baselines
import data
import fit

NAMES = {"linear": "Linear, rescaled", "ot": "``OT'' (2024), rescaled", "geometric": "Geometric mean, rescaled",
         "ours": "Ours"}
ORDER = ["linear", "ot", "geometric", "ours"]


def _evaluate(job):
    row, params = job
    m = fit.MODELS[row.model]
    truth = m["mass"][row.j]
    preds = baselines.predict(m["mass"][row.i], m["mass"][row.k], row.alpha, truth.sum(), m["wave"])
    preds["ours"], info = fit.predict(m, row, params["delta"], params["K"])
    conv = {"ours": info["converged"]}
    rows = [dict(model=row.model, type=row.type, i=row.i, j=row.j, k=row.k, alpha=row.alpha, gap=row.gap,
                 method=k, eps=data.eps(truth, v), converged=conv.get(k, True)) for k, v in preds.items()]
    return rows, {k: v.astype(np.float32) for k, v in preds.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="heldout", choices=["heldout", "dev"])
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    p.add_argument("--limit", type=int, help="random subset of tests (quick check)")
    p.add_argument("--params", default=str(data.RESULTS / "params.json"))
    args = p.parse_args()
    params = json.load(open(args.params))
    fit.MODELS = data.load(args.split)
    tests = data.tests(fit.MODELS)
    if args.limit:
        tests = tests.sample(args.limit, random_state=0)
    recs = data.records(tests)
    with Pool(args.workers) as pool:
        out = pool.map(_evaluate, [(r, params) for r in recs], chunksize=1)
    res = pd.DataFrame([r for rows, _ in out for r in rows])

    tab = data.table(res).reindex(ORDER)
    tab.index = [NAMES[k] for k in tab.index]
    n = res[res.method == "ours"]
    tag = args.split + (f"_limit{args.limit}" if args.limit else "")
    data.SCRATCH.mkdir(parents=True, exist_ok=True)
    res.to_csv(data.SCRATCH / f"tests_{tag}.csv", index=False)
    np.savez_compressed(data.SCRATCH / f"predictions_{tag}.npz", tests=tests.to_records(index=False, column_dtypes={"model": "U16", "type": "U4"}),
                        **{k: np.stack([pr[k] for _, pr in out]) for k in out[0][1]})
    tab.round(2).to_csv(data.RESULTS / f"table_{tag}.csv")
    tab[["II", "Ia", "all"]].to_latex(data.RESULTS / f"table_{tag}.tex", float_format="%.2f")
    print(f"{args.split}: {len(tests)} tests ({(n.type == 'II').sum()} II, {(n.type == 'Ia').sum()} Ia), "
          f"c delta = {params['delta_kms']:.0f} km/s, "
          f"K = {params['K']}, not converged: {int((~res.converged).sum())}")
    print("Eq. 4 error (%), 3000-10000 A, type-balanced, brightness given\n" + tab.round(2).to_string())


if __name__ == "__main__":
    main()
