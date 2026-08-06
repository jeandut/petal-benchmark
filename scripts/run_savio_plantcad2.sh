#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2
#SBATCH --account=fc_moilab
#SBATCH --partition=savio4_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_%A_%a.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_%A_%a.err

# PlantCAD2 c-score eval over complete_combos.tsv (do NOT regenerate the TSV).
# Single Ath smoke:  sbatch scripts/run_savio_plantcad2_ath_smoke.sh
# Array one combo:  sbatch --array=1 scripts/run_savio_plantcad2.sh  # Ath_AT1G19210
# Full array:       sbatch scripts/run_savio_plantcad2.sh
# Aggregate after:  sbatch --dependency=afterok:<array_jobid> scripts/aggregate_plantcad2_results.sh
#   (or run the aggregate python block below via: AGGREGATE_ONLY=1 bash scripts/run_savio_plantcad2.sh)

set -eo pipefail
set -u

export PETAL_REPO_ROOT="${PETAL_REPO_ROOT:-/global/scratch/users/krishijaladi/petal-benchmark}"
source "${PETAL_REPO_ROOT}/scripts/savio_env.sh"
load_petal_train_modules
MANIFEST="${REPO_ROOT}/training_runs/complete_combos.tsv"
RESULTS_DIR="${REPO_ROOT}/results/plantcad2"
MODEL_DIR="${REPO_ROOT}/model_outputs/plantcad2"
LOG_DIR="${REPO_ROOT}/logs"

mkdir -p "${RESULTS_DIR}" "${MODEL_DIR}" "${LOG_DIR}" "${REPO_ROOT}/hf_cache"
cd "${REPO_ROOT}"

if [[ "${AGGREGATE_ONLY:-0}" == "1" ]]; then
  activate_petal_train
  python - <<'PY'
import os
from pathlib import Path
import pandas as pd

repo = Path(os.environ["REPO_ROOT"])
results = repo / "results" / "plantcad2"
summary_paths = sorted(results.glob("cscore_summary_*.csv"))
viz_paths = sorted(results.glob("viz_*.csv"))
if not summary_paths:
    raise SystemExit(f"No per-combo summaries under {results}")

frames = [pd.read_csv(p) for p in summary_paths]
summary = pd.concat(frames, ignore_index=True)
out = results / "cscore_summary_plantcad2.csv"
summary.to_csv(out, index=False)
print(f"Saved combined summary: {out} ({len(summary)} rows)")

viz_frames = []
for path in viz_paths:
    if path.name == "viz_plantcad2.csv":
        continue
    viz_frames.append(pd.read_csv(path))
if viz_frames:
    viz = pd.concat(viz_frames, ignore_index=True)
    viz_out = results / "viz_plantcad2.csv"
    viz.to_csv(viz_out, index=False)
    print(f"Saved combined viz CSV: {viz_out} ({len(viz)} rows)")
print(summary.groupby(["species", "tf", "experiment", "eval_bin"])["auprc"].mean().to_string())
PY
  exit 0
fi

if [[ ! -f "${MANIFEST}" ]]; then
  echo "ERROR: missing ${MANIFEST}; refusing to regenerate. Fix/flag before running."
  exit 1
fi

mapfile -t COMBOS < <(awk -F'\t' '{print $1}' "${MANIFEST}")
mapfile -t COMBO_DIRS < <(awk -F'\t' '{print $2}' "${MANIFEST}")

N_COMBOS="${#COMBOS[@]}"
if [[ "${N_COMBOS}" -ne 12 ]]; then
  echo "ERROR: expected 12 complete combos in ${MANIFEST}, found ${N_COMBOS}. Flagging — not regenerating."
  exit 1
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID required}"
if (( TASK_ID < 0 || TASK_ID >= N_COMBOS )); then
  echo "ERROR: array index ${TASK_ID} out of range 0..$((N_COMBOS - 1))"
  exit 1
fi

COMBO_NAME="${COMBOS[$TASK_ID]}"
COMBO_DIR="${COMBO_DIRS[$TASK_ID]}"

echo "[$(date)] PlantCAD2 task ${TASK_ID}/${N_COMBOS}: ${COMBO_NAME}"
echo "[$(date)] dataset_dir=${COMBO_DIR}"
echo "[$(date)] host=${SLURMD_NODENAME:-unknown} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# Validate baumgart sources still exist for this combo (no rebuild).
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
require_petal_train_smoke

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
  --experiments "A,B" \
  --batch_size 16 \
  --epochs 3 \
  --learning_rate 1e-5 \
  --max_length 512 \
  --precision fp32

echo "[$(date)] DONE ${COMBO_NAME}"
