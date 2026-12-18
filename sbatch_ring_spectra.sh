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

run_dir=${1:?Usage: bash sbatch_ring_spectra.sh RUN_DIR [production|smoke|alias-check] [ANALYSIS_OPTIONS]}
shift
case "${1:-}" in
  ""|--*) preset=production ;;
  production|smoke|alias-check) preset=$1; shift ;;
  *) echo "Unknown preset: $1" >&2; exit 2 ;;
esac
if [[ "${preset}" == alias-check ]] && (( $# > 0 )); then
  echo "The alias-check preset produces two fixed analyses. Use production to pass custom options." >&2
  exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  run_dir="$(cd "${run_dir}" && pwd -P)"
  if [[ ! -f "${run_dir}/ring_complete.json" ]]; then
    completed=()
    for marker in "${run_dir}"/*/ring_complete.json; do
      if [[ -f "${marker}" ]]; then
        completed+=("${marker%/ring_complete.json}")
      fi
    done
    case "${#completed[@]}" in
      0) echo "No ring_complete.json in ${run_dir} or its immediate subdirectories." >&2; exit 2 ;;
      1) run_dir=${completed[0]}; printf 'Using completed run: %s\n' "${run_dir}" ;;
      *) printf 'Several completed runs found. Pass one of these directories:\n' >&2
         printf '  %s\n' "${completed[@]}" >&2
         exit 2 ;;
    esac
  fi
  cd "$(dirname "${BASH_SOURCE[0]}")"
  exec sbatch --chdir="${PWD}" sbatch_ring_spectra.sh "${run_dir}" "${preset}" "$@"
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
case "${preset}" in
  production)
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" --start-step 1500000 "$@"
    ;;
  smoke)
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" \
      --embedding-length 16 --frequency-points 501 --fmin-mhz -100 --fmax-mhz 100 "$@"
    ;;
  alias-check)
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" \
      --start-step 1000000 --fmin-mhz -80 --fmax-mhz 80 --frequency-points 16001 \
      --output-dir "${run_dir}/spectra-fast"
    srun env PYTHONPATH=. python3 -u scripts/analyze_ring_spectra.py "${run_dir}" \
      --start-step 1000000 --decimation 5 --output-dir "${run_dir}/spectra-stride-1000"
    ;;
esac
