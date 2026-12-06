#!/bin/bash
# Fit ell on the 16 dev models, then evaluate on the 6 held-out models (brightness given).
# Usage: sbatch run.sbatch   (from NYU_Poster/code)
#SBATCH --job-name=wfr_poster
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/ql2221/Claude/OT_project/nyu_poster_code/%j.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd /home/ql2221/Claude/OT_project/NYU_Poster/code
PY=/scratch/ql2221/envs/ot_wlf/bin/python
$PY fit.py && $PY evaluation.py --split heldout && $PY evaluation.py --split dev
