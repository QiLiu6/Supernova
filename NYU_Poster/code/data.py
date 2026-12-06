"""Test set of Ramirez et al. (2024, Fig. 3) with the hidden spectrum's brightness given, and its error measure.

A test is a triplet of epochs t_a < t < t_b of one model, inside the type's phase window (Ia -5..30 d, II -120..0 d),
with alpha = (t - t_a) / (t_b - t_a) in [0.45, 0.55] and t_b - t_a <= 45 d. The spectrum at t is hidden; the two
others and its brightness F = sum_j f_t^j (3000-10000 A) are given. Six models are held out (split seed 42); the
other 16 ("dev") are the only ones used to choose parameters.
"""
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]                      # the Supernova repository
REPLICATION = REPO / "replicate_paper_results"                  # holds snprep/ and data/ (see its README.md)
sys.path.insert(0, str(REPLICATION))
from snprep.load import ModelDataset  # noqa: E402

DATASET = REPLICATION / "data" / "processed" / "model_spectra_ot.h5"   # built by replicate_paper_results/run_all.sh data
OUT = Path(__file__).resolve().parent / "results" / "per_test"   # per-test errors
WINDOW = (3000.0, 10000.0)
PHASES = {"Ia": (-5.0, 30.0), "II": (-120.0, 0.0)}
HELDOUT = ("DDC10", "DDC25", "PDDEL1", "PDDEL11", "m15mlt3", "m15z2m3")
ALPHA, MAX_GAP = (0.45, 0.55), 45.0
C_KMS = 299792.458


def load():
    """{model: dict(type, heldout, wave, flux (epochs, bins), t)} with epochs sorted in time."""
    reader = ModelDataset(DATASET)
    out = {}
    for name in reader.names():
        kind = reader.info(name)["type"]
        d = reader.ot_measures(name, window=WINDOW, phase_range=PHASES[kind])
        order = np.argsort(d["t"])
        out[name] = dict(type=kind, heldout=name in HELDOUT, wave=d["wave"], flux=d["mass"][order], t=d["t"][order])
    return out


def triplets(t):
    """All (i, j, k, alpha) with t_i < t_j < t_k, alpha in ALPHA and t_k - t_i <= MAX_GAP."""
    out = []
    for i in range(len(t)):
        for k in range(i + 2, len(t)):
            if t[k] - t[i] > MAX_GAP:
                break
            for j in range(i + 1, k):
                a = (t[j] - t[i]) / (t[k] - t[i])
                if ALPHA[0] <= a <= ALPHA[1]:
                    out.append((i, j, k, a))
    return out


def tests(models, split):
    """One row per test of the 'dev' or 'heldout' models: model, type, i, j, k, alpha, gap."""
    rows = [dict(model=name, type=m["type"], i=i, j=j, k=k, alpha=a, gap=m["t"][k] - m["t"][i])
            for name, m in models.items() if m["heldout"] == (split == "heldout")
            for i, j, k, a in triplets(m["t"])]
    return pd.DataFrame(rows)


def records(df):
    """Rows of a tests frame as picklable objects with attribute access (for multiprocessing)."""
    return [SimpleNamespace(**r) for r in df.to_dict("records")]


def doppler_distances(wave):
    """Distance between neighbouring bin centres in km/s of Doppler velocity, c ln(lambda_{j+1} / lambda_j)."""
    return C_KMS * np.diff(np.log(wave))


def eps(truth, est):
    """Eq. 4 of the paper: mean relative error per bin, in %."""
    return 100 * float(np.mean(np.abs(est - truth) / truth))


def table(df, value="eps"):
    """Type-balanced mean: over the tests of a model, the models of a type, then both types equally.
    df has columns method, type, model, <value>; returns a frame indexed by method with columns II, Ia, all."""
    m = df.groupby(["method", "type", "model"])[value].mean().groupby(["method", "type"]).mean().unstack()
    m["all"] = m[["II", "Ia"]].mean(axis=1)
    return m.sort_values("all")
