#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
  "") preset=production ;;
  --smoke) preset=smoke ;;
  --alias-check) preset=alias-check ;;
  *) echo "Usage: bash scripts/submit_ring_run.sh [--smoke|--alias-check]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Pass at most one preset" >&2
  exit 2
fi

mkdir -p outputs/grid_70_ring
run_dir="$(mktemp -d "${PWD}/outputs/grid_70_ring/${preset}_XXXXXXXX")"
echo "Output directory: ${run_dir}"
gpu_job="$(sbatch --parsable sbatch_grid_70_ring.sh "${run_dir}" "${preset}")"
gpu_job=${gpu_job%%;*}
echo "GPU job: ${gpu_job}"
cpu_job="$(sbatch --parsable --dependency="afterok:${gpu_job}" sbatch_ring_spectra.sh "${run_dir}" "${preset}")"
echo "CPU spectra job: ${cpu_job%%;*}"
