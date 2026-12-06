"""Choose the WFR length scale ell (km/s) on the 16 dev models.

ell is the only parameter of the method: the action's overall scale does not change its minimizer, and the number of
time steps is a numerical setting. We solve every dev test for each ell on a log grid, then on a finer grid around the
best one, and keep the ell with the lowest type-balanced Eq. 4 error. Held-out models are never used.

    python fit.py [--workers N] [--limit N]
writes results/params.json, results/fit_grid.csv (and the per-test errors under data.OUT/fit/).
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import data
from Constraint_UOT_Solver import solve

RESULTS = Path(__file__).resolve().parent / "results"
GRID = [0.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
MODELS = None                                                    # set before forking the workers


def predict(row, ell, constrained=True):
    """WFR prediction of the hidden spectrum of one test (constrained, or the geodesic rescaled afterwards)."""
    m = MODELS[row.model]
    total = m["flux"][row.j].sum()
    rho, info = solve(m["flux"][row.i], m["flux"][row.k], row.alpha, total if constrained else None,
                      data.doppler_distances(m["wave"]), ell)
    return rho * (total / rho.sum()), info


def _score(args):
    row, ell = args
    rho, info = predict(row, ell)
    return dict(model=row.model, type=row.type, i=row.i, j=row.j, k=row.k, ell=ell,
                eps=data.eps(MODELS[row.model]["flux"][row.j], rho), converged=info["converged"])


def sweep(tests, ells, workers):
    jobs = [(row, ell) for ell in ells for row in data.records(tests)]
    with Pool(workers) as pool:
        return pd.DataFrame(pool.map(_score, jobs, chunksize=4))


def main():
    global MODELS
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    p.add_argument("--limit", type=int, help="random subset of dev tests (quick check)")
    args = p.parse_args()
    MODELS = data.load()
    tests = data.tests(MODELS, "dev")
    if args.limit:
        tests = tests.sample(args.limit, random_state=0)

    coarse = sweep(tests, GRID, args.workers)
    best = data.table(coarse.assign(method=coarse.ell)).index[0]
    fine = [] if best == 0 else [best * f for f in (0.5, 0.7, 1.4, 2.0)]
    res = pd.concat([coarse, sweep(tests, fine, args.workers)]) if fine else coarse

    grid = data.table(res.assign(method=res.ell)).rename_axis("ell").sort_index()
    grid["not_converged"] = res.groupby("ell").converged.apply(lambda c: int((~c).sum()))
    ell = float(grid["all"].idxmin())
    RESULTS.mkdir(exist_ok=True)
    (data.OUT / "fit").mkdir(parents=True, exist_ok=True)
    res.to_csv(data.OUT / "fit" / "dev_tests.csv", index=False)
    grid.round(3).to_csv(RESULTS / "fit_grid.csv")
    json.dump(dict(ell_kms=ell, dev_error=grid.loc[ell].round(3).to_dict(), n_dev_tests=len(tests),
                   metric="Eq. 4 (%), 3000-10000 A, type-balanced, brightness given"),
              open(RESULTS / "params.json", "w"), indent=1)
    print(grid.round(3).to_string(), f"\nchosen ell = {ell:g} km/s")


if __name__ == "__main__":
    main()
