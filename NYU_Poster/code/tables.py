"""Tables of both error measures from the saved predictions (evaluate.py), without re-solving.

  eps      Eq. 4 of the paper: mean over bins of |f_pred - f_true| / f_true (relative error per bin)
  eps_abs  sum over bins of |f_pred - f_true| / F_t (absolute error, flux-weighted)
Both in %, 3000-10000 A, type-balanced (tests of a model, models of a type, both types equally), brightness given.

    python tables.py [--split heldout dev]
writes results/table_<split>_metrics.csv and .tex.
"""
import argparse

import numpy as np
import pandas as pd

import data
from evaluate import NAMES, ORDER


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", nargs="+", default=["heldout", "dev"])
    args = p.parse_args()
    for split in args.split:
        pred = np.load(data.SCRATCH / f"predictions_{split}.npz")
        tests = pd.DataFrame(pred["tests"])
        models = data.load(split)
        rows = []
        for n, r in enumerate(data.records(tests)):
            truth = models[r.model]["mass"][r.j]
            for k in ORDER:
                rows.append(dict(method=k, type=r.type, model=r.model, eps=data.eps(truth, pred[k][n]),
                                 eps_abs=data.eps_abs(truth, pred[k][n])))
        res = pd.DataFrame(rows)
        tab = pd.concat({"Relative (Eq. 4)": data.table(res, value="eps"),
                         "Absolute": data.table(res, value="eps_abs")}, axis=1).reindex(ORDER)
        tab.index = [NAMES[k] for k in tab.index]
        tab.round(2).to_csv(data.RESULTS / f"table_{split}_metrics.csv")
        tab.to_latex(data.RESULTS / f"table_{split}_metrics.tex", float_format="%.2f", multicolumn_format="c")
        print(f"{split}: {len(tests)} tests, error in %, 3000-10000 A, type-balanced, brightness given")
        print(tab.round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
