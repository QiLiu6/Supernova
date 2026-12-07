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
| `NYU_Poster/` | poster (`poster.tex`) and the method's code (`code/`, see "Poster method" below) |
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

## Poster method (`NYU_Poster/code/`, status 2026-12-06)

The old poster code (`Constraint_UOT_Solver.py`, etc.) was replaced; it is in git history at commit 043cff1. The new
code was written from the poster's Methodology, not from the old solver.

**Method as implemented (version 1):** least action between f_a and f_b in x = ln(λ/λ0) with ρ = λf, the
unbalanced continuity equation, action ∫∫ (w² + δ²(g − g_phys)²) ρ dx ds, and the brightness Σρ_α = F_t imposed as a
constraint. Decisions taken with the user:
- **Grid:** the native 1400 bins of 5 Å; cell masses M_j = f_j Δλ_j; the window is closed (zero flux at 3000 and
  10000 Å).
- **g_phys:**
  - T_a and T_b come from a least-squares Planck fit to log f_a and log f_b.
  - T(s) is linear in s.
  - The scale S(s) makes the black body match F_a, F_t and F_b, with log F piecewise linear in s.
  - g_phys = ∂_s log[S·B_λ(T)], in a discrete form that makes a pure black-body path cost exactly 0.
- **δ:**
  - Physical prior δ0 = σ_ω/σ_g from dev pairs (`prior.py`): c·δ0 ≈ 5,600 km/s.
  - δ is then fitted on the 16 dev models only, as the single fitted parameter.
- **Solver:**
  - Finite volume in space; K time steps with a node exactly at α.
  - Newton's method with a log barrier on the masses, starting from a large barrier weight and shrinking it by 10×
    per stage.
  - The brightness is an equality row of each Newton step.
  - Linear solves use a banded Cholesky after a cell-major reordering. SuperLU's default pivoting was about 1000×
    slower.
  - Warm starts across δ.
- **Fit and evaluation:**
  - The fit uses K = 8; evaluation uses K = 16. From K = 8 to 32 the mean error moves about 0.02 pp.
  - The δ search is coarse-to-fine: 7 values from δ0/100 to 10·δ0, then ±10^0.25 around the best.
  - The g_phys = 0 ablation was dropped at the user's request.

**Files:**

| File | Content |
|---|---|
| `data.py` | Triplets, split, the Eq. 4 error `eps`, the absolute error `eps_abs` (Σ\|Δf\| / F_t), the type-balanced `table`, the ln-λ grid. |
| `blackbody.py` | Planck fit and the reference path R and g_phys. |
| `solver.py` | `solve(...)` (v1), `solve_v2(...)` and `no_transport(...)` (v2). |
| `baselines.py` | Linear, geometric and "OT" (2024), all rescaled to F_t. |
| `prior.py` | σ_ω, σ_g and δ0, from dev pairs only. |
| `fit.py` | The δ search on dev. |
| `evaluate.py` | Tables and saved predictions. |
| `tables.py` | Both error measures, from the saved predictions. |
| `figures.py` | `example_heldout.png` and `delta_dev.png`. |
| `tests/test_solver.py` | v1: 6 checks (CVXPY agreement, black-body path free, exact brightness, Fisher–Rao and large-δ limits); all pass. |
| `tests/test_solver_v2.py` | v2: 16 checks (see Version 2); all pass. |
| `run.sbatch` | Runs the steps; `STEPS="fit evaluate figures" sbatch run.sbatch`; `VERSION=v2` for version 2. |

Results are in `code/results/`; per-test errors and predictions are in `/scratch/ql2221/Claude/Supernova/method/`.
cvxpy and clarabel were installed into the env for the tests.

**Results of version 1 (Slurm 25864187).**
- The fitted δ is at the small-δ plateau, c·δ ≈ 32 km/s. Dev error is flat for c·δ ≤ 1,000 km/s and rises above it
  (10.93% at δ0, 15.8% at 56,000 km/s), so transport does not help.
- Counts: 258 held-out triplets (102 II, 156 Ia) and 844 dev. The poster's 253/838 is wrong.

Held-out (relative = Eq. 4; absolute = Σ|Δf| / F_t; %, type-balanced, true F_t given):

| Method | Relative II | Relative Ia | Relative all | Absolute II | Absolute Ia | Absolute all |
|---|---|---|---|---|---|---|
| Linear | 4.96 | 11.58 | 8.27 | 3.25 | 8.73 | 5.99 |
| "OT" (2024) | 4.09 | 10.43 | 7.26 | 2.99 | 8.04 | 5.51 |
| Geometric | **3.89** | **10.42** | **7.15** | **2.91** | **8.04** | **5.47** |
| Ours v1 | 4.61 | 10.49 | 7.55 | 3.15 | 9.06 | 6.11 |

Dev, relative (Eq. 4): ours 10.74, geometric 8.29, "OT" 8.36, linear 10.85.

**Diagnosis.**
- With no transport, the growth cost decides how each bin averages over time. A cost ∫ρ^q g² dx gives a power mean
  with p = q/2.
- The poster's ρ-weighted cost (q = 1) gives a square-root mean of f/R on a time axis warped by R. Measured, it
  behaves like the linear mean relative to the black body (7.55).
- Eq. 4 rewards log-space averaging. Closed-form power means on held-out, rescaled:
  - plain: p = 1: 8.91, p = ½: 7.89, p = 0: 7.15;
  - relative to the black body: p = 1: 7.55, p = ½: 7.37, p = 0: 7.24 (Ia 10.16, the best Ia of anything; II 4.31).
- Neither a smaller δ nor finer time steps fixes this: δ only switches transport on or off.

**Version 2 (done 2026-12-06, Slurm 25868268): unweighted growth cost.**
  𝒜 = ∫∫ w² ρ/F(s) dx ds + δ² (1/|X|) ∫∫ (g − g_phys)² dx ds,  F(s) the log-linear brightness path through F_a, F_t, F_b.
- **Code:** `solver.solve_v2`, `solver.no_transport`; `--version v2` in `prior.py`, `fit.py`, `evaluate.py`,
  `tables.py`; `VERSION=v2 STEPS="prior fit evaluate tables" sbatch run.sbatch`. v2 outputs carry a `_v2` suffix and
  v1 outputs are unchanged.
- **Discretization (chosen with the user):** growth per step = created mass Z over the logarithmic mean
  Λ(M_k, M_k+1), and dt·g_phys = ln(R_k+1/R_k). Without transport, Z/Λ = Δln M exactly, so the δ → 0 limit is exact
  for every K and a black-body path costs exactly 0.
- **Brightness (chosen with the user):** kept as a hard constraint. With an unweighted cost its Lagrange condition is
  ln M_j − ŷ_j = c·M_j/h_j, so the correction falls mostly on the bright bins (Lambert-W closed form,
  `no_transport`); it is not a uniform rescaling.
- **Solver:** Newton with the exact Hessian when it is positive definite, Gauss–Newton otherwise, projected on the
  brightness row, banded Cholesky, started from the closed-form no-transport path.
- **Prior:** σ_g averaged uniformly over ln λ: δ0 = 0.0164 (c·δ0 = 4,900 km/s), in `results/prior_v2.json`.
- **Tests:** `tests/test_solver_v2.py`, 16 tests; with v1's 6, all 22 pass. They check the log-mean derivatives, the
  closed form against an independent SLSQP solve, that a black-body path is free, the exact brightness, the action
  against a loop formula, local optimality, random starts, and the degeneracy below.

**Finding: version 2 is ill-posed once transport matters.** Growth is unweighted and transport is ρ-weighted, so the
cheapest path empties faint cells by transport, where Z = 0 and growth costs nothing, and refills them later. The
infimum has M → 0 and there is no minimizer. On dev spectra this starts at c·δ ≈ 150 km/s (94 of 844 solves fail)
and is widespread at 490 km/s (604 fail). Even a cleanly shifted line never moves: it fades in place, or cells
empty. The same holds for any growth weight ρ^q with q < 1; v1 (q = 1) is convex and well posed. So the δ search
for v2 is restricted to δ0·10^{−3…−1}, and only deltas where every dev solve converged are eligible.
- **Dev fit (K = 8):** flat at 9.756 for c·δ ≤ 49 km/s, then 9.83 and 10.18. The fitted c·δ is 3 km/s, at the
  plateau, so **v2 = its no-transport limit**.

Held-out (%, type-balanced, true F_t given; relative = Eq. 4, absolute = Σ|Δf| / F_t):

| Method | Relative II | Relative Ia | Relative all | Absolute II | Absolute Ia | Absolute all |
|---|---|---|---|---|---|---|
| Linear | 4.96 | 11.58 | 8.27 | 3.25 | 8.73 | 5.99 |
| "OT" (2024) | 4.09 | 10.43 | 7.26 | 2.99 | **8.04** | 5.51 |
| Geometric | **3.89** | 10.42 | 7.15 | **2.91** | **8.04** | **5.47** |
| Geometric relative to the black body, rescaled | 4.31 | 10.16 | 7.24 | 3.14 | 8.36 | 5.75 |
| Ours v1 | 4.61 | 10.49 | 7.55 | 3.15 | 9.06 | 6.11 |
| Ours v2 (= no-transport limit) | 4.30 | **9.98** | **7.14** | 3.14 | 8.26 | 5.70 |

Dev, relative (Eq. 4): geometric 8.29, "OT" 8.36, v2 9.76, geometric relative to the black body 9.84, v1 10.74,
linear 10.85.

**Reading of the results.**
- v2 ties the geometric mean on held-out and has the best SN Ia score of any method. On dev, the only split we may
  choose on, the plain geometric mean wins clearly.
- The difference is SN II: dividing by the black body hurts it on dev (4.88 → 7.69).
- Neither v1 nor v2 gains anything from transport on Eq. 4.
- The black-body reference is the larger lever, and it helps Ia but hurts II.

**Barycenter (static) view (discussed 2026-12-06).** Because the brightness is fixed only at α, the problem splits
exactly at α: ρ_α = argmin_{∫ρ = F_t} (1−α) C(f_a, ρ) + α C(ρ, f_b), where C is the unit-time least action.
- **v1 with g_phys = 0:** C is WFR / Hellinger–Kantorovich, with static cost
  4δ² [∫ −log cos²(min(|x−x'|/2δ, π/2)) dγ + KL(γ₁|μ) + KL(γ₂|ν)]. The problem is convex and solvable by
  unbalanced Sinkhorn with one extra multiplier for the brightness.
- **With g_phys:** the closest static form is this barycenter of f/R, times R_α. It is exact without transport.
- **v2:** no static form, consistent with its ill-posedness.
- **Untried:** the HK barycenter of black-body-divided spectra with the brightness constraint.

**Poster fixes to make on Overleaf:**
- Eq. (2) still says "ω_s = f/λ".
- The velocity is written w_s in Eq. (2) but ω_s in Eq. (3).
- The source term has ρ_t where it should be ρ_s.
- The triplet counts should be 258/844, not 253/838.

## Working rules

- Experiments go through Slurm; run a small check first.
- Keep the 6 held-out models out of any parameter choice.
- Large outputs go to `/scratch`, not `/home` (the home file quota is tight).
- Do not commit `data/raw`, `data/processed` or `__pycache__`.
- Design methods from the poster/paper, not from old code; walk through design choices with the user one at a time.
