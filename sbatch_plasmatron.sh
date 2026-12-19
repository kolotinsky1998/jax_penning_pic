#!/bin/bash
#SBATCH --job-name=penning_plasmatron
#SBATCH --output=output_plasmatron_%A_%a
#SBATCH --error=err_plasmatron_%A_%a
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=rocky
#SBATCH --account=proj_1827
#SBATCH --array=0-1
set -euo pipefail

root=${1:?Use bash submit_plasmatron.sh}
case "${2:-production}" in
  production) steps=5000000; start=1500000; fields=100000 ;;
  smoke) steps=3200; start=1000; fields=3200 ;;
  *) echo "Unknown preset" >&2; exit 2 ;;
esac
current=5
case "${SLURM_ARRAY_TASK_ID}" in
  0) name=reference; set -- ;;
  1) name=plasmatron_${current}A; set -- --plasmatron-enabled ;;
  *) exit 2 ;;
esac
srun --gpus=1 env PYTHONPATH=. JAX_PLATFORMS=cuda python3 -u scripts/run_simulation_circle_gyro_new.py \
  --grid-size 70 --poisson-solver direct_inverse --disable-rho-filter \
  --macro-particle-weight 110482368 --max-electrons 300000 --max-ions 300000 \
  --it-num "$steps" --log-interval 100 --field-dump-interval "$fields" \
  --particle-sample-stride 0 --ring-dump-interval 100 --ring-n-theta 128 \
  --ring-radii 0.35 0.50 0.55 0.60 0.65 0.70 0.75 0.80 \
  --plasmatron-diagnostics --plasmatron-start-step "$start" \
  --plasmatron-radius-fraction 0.65 --plasmatron-theta-deg 0 --plasmatron-sigma-cells 2 \
  --plasmatron-ti-ev 0.3 --plasmatron-current "$current" \
  --output-dir "$root/$name" "$@"
