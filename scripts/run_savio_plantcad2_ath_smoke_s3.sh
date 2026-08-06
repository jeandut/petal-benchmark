#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2_ath_s3
#SBATCH --account=fc_moilab
#SBATCH --partition=savio3_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_smoke_s3_%j.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_smoke_s3_%j.err

# Same Ath smoke as A5000 job, on savio3_gpu for sooner start.
export PETAL_REPO_ROOT=/global/scratch/users/krishijaladi/petal-benchmark
# Reuse main smoke body via sourcing after stripping SBATCH - just exec the python path
set -eo pipefail
# module activate scripts reference unset vars; disable nounset around loads
set +u
source "${PETAL_REPO_ROOT}/scripts/savio_env.sh"
load_petal_train_modules
cd "${REPO_ROOT}"
COMBO_NAME="Ath_AT1G19210"
COMBO_DIR="${REPO_ROOT}/training_runs/combo_datasets/${COMBO_NAME}"
activate_petal_train
export PETAL_ALLOW_UNVERIFIED_ENV=1
require_petal_train_smoke
set -u
export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache" HF_HUB_DISABLE_TELEMETRY=1
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
TORCH_INFO="$(python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')")"
pip freeze | sort > data/logs/petal_train_pip_freeze.txt
{
  echo "# petal_train env freeze (job ${SLURM_JOB_ID:-local} savio3)"
  echo "# created: $(date -Iseconds)"
  echo "# host: $(hostname)"
  echo "# git_sha: ${GIT_SHA}"
  echo "# torch: ${TORCH_INFO}"
  echo "# cli: --precision fp32 --learning_rate 1e-5 --epochs 3 --experiments A"
  cat data/logs/petal_train_pip_freeze.txt
} > "data/logs/petal_train_env_freeze_job_${SLURM_JOB_ID:-local}.txt"

OUT_DIR="${REPO_ROOT}/model_outputs/plantcad2/${COMBO_NAME}"
SUMMARY_OUT="${REPO_ROOT}/results/plantcad2/cscore_summary_${COMBO_NAME}.csv"
VIZ_OUT="${REPO_ROOT}/results/plantcad2/viz_${COMBO_NAME}.csv"
mkdir -p "${OUT_DIR}" results/plantcad2
python scripts/02b_plantcad2_training.py \
  --mode cscore_eval \
  --dataset_dir "${COMBO_DIR}" \
  --output_dir "${OUT_DIR}" \
  --summary_output "${SUMMARY_OUT}" \
  --viz_output "${VIZ_OUT}" \
  --combo_name "${COMBO_NAME}" \
  --model_name "${REPO_ROOT}/model_outputs/plantcad2/base_PlantCAD2-Small-l24-d0768" \
  --model_label "PlantCAD2-Small" \
  --project "PETAL-benchmark-plantcad2" \
  --experiments "A" \
  --batch_size 8 \
  --epochs 3 \
  --learning_rate 1e-5 \
  --max_length 512 \
  --precision fp32
echo "[$(date)] DONE ${COMBO_NAME} on savio3"
