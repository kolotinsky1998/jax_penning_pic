#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in
  "") preset=production ;;
  --smoke) preset=smoke ;;
  *) echo "Usage: bash submit_plasmatron.sh [--smoke]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "Expected at most one preset" >&2; exit 2; fi
command -v sbatch >/dev/null || { echo "Run on the HSE login node with Slurm" >&2; exit 127; }
mkdir -p outputs/plasmatron_70
root=$(mktemp -d "${PWD}/outputs/plasmatron_70/${preset}_XXXXXXXX")
echo "Experiment: ${root}"
gpu=$(sbatch --parsable --chdir="${PWD}" sbatch_plasmatron.sh "$root" "$preset")
gpu=${gpu%%;*}
echo "GPU array: ${gpu}"
cpu=$(sbatch --parsable --chdir="${PWD}" --dependency="afterok:${gpu}" sbatch_plasmatron_analysis.sh "$root")
echo "CPU analysis: ${cpu%%;*}"
