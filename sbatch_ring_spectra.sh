#!/bin/bash
#SBATCH --job-name=penning_ring_music
#SBATCH --output=output_penning_ring_music_%j
#SBATCH --error=err_penning_ring_music_%j
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=rocky
#SBATCH --account=proj_1827

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

run_dir=${1:?pass the simulation output directory}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
case "${2:-production}" in
  production)
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" --start-step 1500000
    ;;
  smoke)
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" \
      --embedding-length 16 --frequency-points 501 --fmin-mhz -100 --fmax-mhz 100
    ;;
  alias-check)
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" \
      --start-step 1000000 --fmin-mhz -80 --fmax-mhz 80 --frequency-points 16001 \
      --output-dir "${run_dir}/spectra-fast"
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" \
      --start-step 1000000 --decimation 5 --output-dir "${run_dir}/spectra-stride-1000"
    ;;
  *) echo "Unknown preset: $2" >&2; exit 2 ;;
esac
