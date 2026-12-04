#!/bin/bash
#SBATCH --job-name=penning_70_rings
#SBATCH --output=output_penning_70_rings_%j
#SBATCH --error=err_penning_70_rings_%j
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=rocky
#SBATCH --account=proj_1827

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

output_dir=${1:?pass the output directory}
case "${2:-production}" in
  production) steps=5000000; ring_interval=1000; field_interval=100000 ;;
  smoke) steps=2000; ring_interval=20; field_interval=2000 ;;
  alias-check) steps=2000000; ring_interval=200; field_interval=100000 ;;
  *) echo "Unknown preset: $2" >&2; exit 2 ;;
esac

time srun --gpus=1 env PYTHONPATH=. python3 -u scripts/run_simulation_circle_gyro_new.py \
  --grid-size 70 --poisson-solver direct_inverse --disable-rho-filter \
  --macro-particle-weight 110482368 --max-electrons 200000 --max-ions 200000 \
  --it-num "${steps}" --log-interval 100 --field-dump-interval "${field_interval}" \
  --particle-sample-stride 0 --ring-dump-interval "${ring_interval}" \
  --ring-radii 0.35 0.5 0.65 --ring-n-theta 128 --output-dir "${output_dir}"
