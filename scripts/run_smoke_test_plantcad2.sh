#!/usr/bin/env bash
#SBATCH --job-name=petal_smoke
#SBATCH --account=fc_moilab
#SBATCH --partition=savio4_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_smoke_%j.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_smoke_%j.err

# GPU smoke test for the pinned petal_train env.
# Submit: sbatch scripts/run_smoke_test_plantcad2.sh
set -eo pipefail

export PETAL_REPO_ROOT="${PETAL_REPO_ROOT:-/global/scratch/users/krishijaladi/petal-benchmark}"
source "${PETAL_REPO_ROOT}/scripts/savio_env.sh"
load_petal_train_modules
set -u
mkdir -p "${REPO_ROOT}/logs"
cd "${REPO_ROOT}"

activate_petal_train

export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1

python scripts/smoke_test_plantcad2_env.py --bf16

STAMP="${REPO_ROOT}/.venvs/petal_train/SMOKE_TEST_PASSED"
{
  echo "passed_at=$(date -Iseconds)"
  echo "host=${SLURMD_NODENAME:-unknown}"
  echo "job_id=${SLURM_JOB_ID:-local}"
} > "${STAMP}"
echo "[$(date)] Wrote ${STAMP}"
