# Supernova: interpolating supernova spectra in time

Agent guide for this repository (github.com/QiLiu6/Supernova). Read this first.

Class project (L2MD, NYU, Fall 2026; Yixiao Feng, Sara Vargas, Qi Liu). Poster: `NYU_Poster/poster.tex`.
Baseline paper: M. Ramirez et al. 2024, *A novel optimal transport-based approach for interpolating spectral time
series*, A&A, [arXiv:2409.10701](https://arxiv.org/abs/2409.10701); authors' code github.com/mramirezz/STS_OT.

## The task

- A spectrum f_t(λ) ≥ 0 is the flux of the supernova at wavelength λ observed at time t. Its brightness is
  F_t = ∫ f_t(λ) dλ (on the grid: the sum of the bin masses over 3000–10000 Å).
- **Given** two spectra f_a, f_b at times a < b and the brightness F_t at a time t in between, **predict** f_t.
- The brightness counts as known because photometry (brightness) is sampled far more densely in time than
  spectroscopy.

## Evaluation protocol (Ramirez et al. 2024, Test 1 / Fig. 3)

- **Test cases:** all triplets t_a < t < t_b of epochs of one model with α = (t − t_a)/(t_b − t_a) ∈ [0.45, 0.55]
  and t_b − t_a ≤ 45 d, inside the type's phase window (Ia −5…30 d, II −120…0 d). That gives 1102 triplets
  (644 Ia, 458 II).
- **Split:** 6 held-out models (split seed 42): DDC10, DDC25, PDDEL1, PDDEL11, m15mlt3, m15z2m3. They give 258
  test triplets. The other 16 models (844 triplets) are the only ones used to choose parameters.
- **Error:** Eq. 4 of the paper, ε = (1/n) Σ_λ |f_true − f_pred| / f_true over the n = 1400 bins of 3000–10000 Å.
- **Baseline to beat:** linear interpolation of the unit-sum shapes, rescaled to F_t; and the paper's "OT", which
  in practice is a pixel-wise geometric mean (see Known issues).
- Always quote with a score: the error measure, the wavelength window, the split, how brightness enters (true F_t
  or something else), and how scores are averaged over models and types.

## Data

CMFGEN simulations, noiseless (Dessart et al. 2014 for SN Ia, 2013 for SN II), from Zenodo. 5 Å bins, 3000–10000 Å
(J = 1400 bins). Day 0 is the brightest day (V maximum for Ia; for II, the plateau-to-tail transition t_PT).

| | SN Ia (exploding white dwarfs) | SN II (collapsing massive stars) |
|---|---|---|
| models | 16 | 6 |
| phase window | −5 to 30 d | −120 to 0 d |
| spectra per model / total | 12–14 / 199 | 20–27 / 138 |
| mean spacing | 2.7 d | 4.6 d |

The paper also uses black bodies (5000–10000 K, its Fig. 2) and 141 observed supernovae (its Fig. 6).

Read the data with `snprep.load.ModelDataset().ot_measures(name, window=(3000, 10000), phase_range=...)`. It returns
`wave, mass, total, t`. **`mass` does not sum to 1**: the shape is `rho = mass / total[:, None]`.

## Layout

| Path | Content |
|---|---|
| `replicate_paper_results/` | self-contained replication of the paper: data pipeline (`snprep/`, `scripts/`, `data/`), replication code (`otrep/`, `fig*.py`), results (`outputs/`), docs (`README.md`, `methods.md`, `replicate_results.md`) |
| `NYU_Poster/` | poster (`poster.tex`) and its code (`code/`: fit on dev models, evaluate on held-out models) |
| `physically_motivated_wfr_loss.tex` | notes on the WFR loss (method; Overleaf-synced) |

## Recreating the replication

```bash
cd replicate_paper_results
conda env create -f environment.yml && conda activate supernova   # or: pip install -r requirements.txt
bash run_all.sh          # downloads (~1 GB, network) and builds the data, runs tests and every figure
```

Details in `replicate_paper_results/README.md`. The figure step takes about 12 min on 16 cores with the default
`BACKEND=numpy` (batched NumPy port of POT); with POT itself (`BACKEND=pot`) it is many times slower. `data/raw/` and `data/processed/` are not in git; regenerate them.

**On the NYU cluster (Qi's setup):**
- env: `/scratch/ql2221/envs/supernova` (Python 3.13, numpy 2.5, POT 0.9.7);
- data: `replicate_paper_results/data/{raw,processed}` are symlinks to `/scratch/ql2221/Claude/Supernova/data/`;
- logs: `/scratch/ql2221/Claude/Supernova/logs/`;
- Slurm: `--partition=cpu_short --account=torch_pr_347_courant`. Keep `--mem` ≤ 16G while a 100G Jupyter job
  runs, or the job pends on QOSMaxMemoryPerUser.

## Known issues and gaps of the replication

1. **The paper's "OT" barely transports.** The authors' code runs 10 Sinkhorn iterations at reg = 5e-7, which gives
   the pixel-wise geometric mean. Converged balanced OT (exact W2) is far worse than linear interpolation, because the
   colour change shifts every line by 100–200 Å.
2. **SN Ia Test 1 does not match the paper quantitatively.** We get a median ε of 20.5% at a 25 d gap, against the
   paper's "below 10%". SN II matches. The cause is not known.
3. **Departures from the paper.** Brightness comes from the true `total` instead of the paper's photometric
   calibration, and the photometric validation (Figs. 7, 8, C.1, C.2) is not reproduced. Several settings the paper
   leaves open were chosen by us (`methods.md` §7).
4. `outputs/example_supernova_spectrum.png` has no script that produces it.
5. The section "Paired test of hidden brightness" at the end of `replicate_results.md` refers to code (`wfr/`) and
   a README section in the older OT_project repository that are not in this repo.
6. `NYU_Poster/code/Constraint_UOT_Solver.py`'s self-check (`__main__`) imports `wfr/geodesic.py`, which is not in
   this repo.

## Working rules

- Experiments go through Slurm; run a small check first.
- Keep the 6 held-out models out of any parameter choice.
- Large outputs go to `/scratch`, not `/home` (the home file quota is tight).
- Do not commit `data/raw`, `data/processed` or `__pycache__`.
