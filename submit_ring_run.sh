#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

case "${1:-}" in
  "") preset=production ;;
  --smoke) preset=smoke ;;
  --alias-check) preset=alias-check ;;
  *) echo "Usage: bash sbatch_grid_70_ring.sh [--smoke|--alias-check]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Pass at most one preset" >&2
  exit 2
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch was not found. Run this command on the Slurm login node." >&2
  exit 127
fi

mkdir -p outputs/grid_70_ring
run_dir="$(mktemp -d "${PWD}/outputs/grid_70_ring/${preset}_XXXXXXXX")"
echo "Output directory: ${run_dir}"
gpu_job="$(sbatch --parsable --chdir="${PWD}" sbatch_grid_70_ring.sh "${run_dir}" "${preset}")"
gpu_job=${gpu_job%%;*}
echo "GPU job: ${gpu_job}"
cpu_job="$(sbatch --parsable --chdir="${PWD}" --dependency="afterok:${gpu_job}" sbatch_ring_spectra.sh "${run_dir}" "${preset}")"
echo "CPU spectra job: ${cpu_job%%;*}"
