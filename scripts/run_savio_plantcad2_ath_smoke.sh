#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2_ath_smoke
#SBATCH --account=fc_moilab
#SBATCH --partition=savio4_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_smoke_%j.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_smoke_%j.err

# Single-combo Ath smoke: smallest combo Ath_AT1G19210, Exp A only, fp32.
# Submit: sbatch scripts/run_savio_plantcad2_ath_smoke.sh

set -eo pipefail
set -u

export PETAL_REPO_ROOT="${PETAL_REPO_ROOT:-/global/scratch/users/krishijaladi/petal-benchmark}"
source "${PETAL_REPO_ROOT}/scripts/savio_env.sh"
load_petal_train_modules
MANIFEST="${REPO_ROOT}/training_runs/complete_combos.tsv"
RESULTS_DIR="${REPO_ROOT}/results/plantcad2"
MODEL_DIR="${REPO_ROOT}/model_outputs/plantcad2"
LOG_DIR="${REPO_ROOT}/logs"
DATA_LOG_DIR="${REPO_ROOT}/data/logs"
COMBO_NAME="Ath_AT1G19210"
COMBO_INDEX=1

mkdir -p "${RESULTS_DIR}" "${MODEL_DIR}" "${LOG_DIR}" "${DATA_LOG_DIR}" "${REPO_ROOT}/hf_cache"
cd "${REPO_ROOT}"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "ERROR: missing ${MANIFEST}"
  exit 1
fi

mapfile -t COMBOS < <(awk -F'\t' '{print $1}' "${MANIFEST}")
mapfile -t COMBO_DIRS < <(awk -F'\t' '{print $2}' "${MANIFEST}")

if [[ "${COMBOS[$COMBO_INDEX]}" != "${COMBO_NAME}" ]]; then
  echo "ERROR: manifest index ${COMBO_INDEX} is ${COMBOS[$COMBO_INDEX]}, expected ${COMBO_NAME}"
  exit 1
fi

COMBO_DIR="${COMBO_DIRS[$COMBO_INDEX]}"

echo "[$(date)] PlantCAD2 Ath smoke: ${COMBO_NAME}"
echo "[$(date)] dataset_dir=${COMBO_DIR}"
echo "[$(date)] host=${SLURMD_NODENAME:-unknown} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

for BIN in c1 c2c3 c4; do
  SRC="${REPO_ROOT}/baumgart_datasets/${COMBO_NAME}_${BIN}_dataset.csv"
  if [[ ! -f "${SRC}" ]]; then
    echo "ERROR: missing ${SRC}"
    exit 1
  fi
done
if [[ ! -d "${COMBO_DIR}" ]]; then
  echo "ERROR: combo dir missing: ${COMBO_DIR}"
  exit 1
fi

activate_petal_train
export PETAL_ALLOW_UNVERIFIED_ENV="${PETAL_ALLOW_UNVERIFIED_ENV:-1}"
require_petal_train_smoke

# Env freeze for reproducibility (also captured in petal_train_env_spec.md on login node).
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
TORCH_INFO="$(python -c "import torch; print(torch.__version__, torch.cuda.is_available())")"
pip freeze | sort > "${DATA_LOG_DIR}/petal_train_pip_freeze.txt"
{
  echo "# petal_train env freeze (job ${SLURM_JOB_ID:-local})"
  echo "# created: $(date -Iseconds)"
  echo "# host: $(hostname)"
  echo "# git_sha: ${GIT_SHA}"
  echo "# modules: gcc/11.4.0 ml/pytorch/2.3.1-py3.11.7"
  echo "# torch: ${TORCH_INFO}"
  echo "# sbatch: sbatch scripts/run_savio_plantcad2_ath_smoke.sh"
  echo "# cli: --precision fp32 --learning_rate 1e-5 --epochs 3 --experiments A"
  cat "${DATA_LOG_DIR}/petal_train_pip_freeze.txt"
} > "${DATA_LOG_DIR}/petal_train_env_freeze_job_${SLURM_JOB_ID:-local}.txt"

export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1

OUT_DIR="${MODEL_DIR}/${COMBO_NAME}"
SUMMARY_OUT="${RESULTS_DIR}/cscore_summary_${COMBO_NAME}.csv"
VIZ_OUT="${RESULTS_DIR}/viz_${COMBO_NAME}.csv"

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
  --batch_size 16 \
  --epochs 3 \
  --learning_rate 1e-5 \
  --max_length 512 \
  --precision fp32

echo "[$(date)] DONE ${COMBO_NAME}"
echo "[$(date)] summary=${SUMMARY_OUT}"
echo "[$(date)] stability=${OUT_DIR}/cscore_eval_A_train_c4/run_stability.json"
