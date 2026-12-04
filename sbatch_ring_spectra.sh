#!/bin/bash
#SBATCH --job-name=penning_ring_music
#SBATCH --output=output_penning_ring_music_%j
#SBATCH --error=err_penning_ring_music_%j
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=rocky
#SBATCH --account=proj_1827

set -euo pipefail

run_dir=${1:?Usage: bash sbatch_ring_spectra.sh RUN_DIR [production|smoke|alias-check]}
case "${2:-production}" in
  production|smoke|alias-check) ;;
  *) echo "Unknown preset: $2" >&2; exit 2 ;;
esac
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  run_dir="$(cd "${run_dir}" && pwd -P)"
  cd "$(dirname "${BASH_SOURCE[0]}")"
  exec sbatch --chdir="${PWD}" sbatch_ring_spectra.sh "${run_dir}" "${2:-production}"
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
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
esac
