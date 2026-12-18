#!/bin/bash
#SBATCH --job-name=penning_plasmatron_analysis
#SBATCH --output=output_plasmatron_analysis_%j
#SBATCH --error=err_plasmatron_analysis_%j
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=rocky
#SBATCH --account=proj_1827
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
srun env PYTHONPATH=. MPLBACKEND=Agg python3 -u scripts/analyze_plasmatron.py "${1:?Pass the experiment directory}"
