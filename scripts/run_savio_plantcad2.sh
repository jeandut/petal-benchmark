#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2
#SBATCH --account=co_moilab
#SBATCH --partition=savio4_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
#SBATCH --output=/global/home/users/krishijaladi/petal-benchmark/logs/petal_cad2_%A_%a.log
#SBATCH --error=/global/home/users/krishijaladi/petal-benchmark/logs/petal_cad2_%A_%a.err

# PlantCAD2 c-score eval over complete_combos.tsv (do NOT regenerate the TSV).
# Smoke one combo:  sbatch --array=3 scripts/run_savio_plantcad2.sh
# Full array:       sbatch scripts/run_savio_plantcad2.sh
# Aggregate after:  sbatch --dependency=afterok:<array_jobid> scripts/aggregate_plantcad2_results.sh
#   (or run the aggregate python block below via: AGGREGATE_ONLY=1 bash scripts/run_savio_plantcad2.sh)

set -eo pipefail
module load gcc/11.4.0
module load ml/pytorch/2.3.1-py3.11.7
set -u

REPO_ROOT="${HOME}/petal-benchmark"
MANIFEST="${REPO_ROOT}/training_runs/complete_combos.tsv"
RESULTS_DIR="${REPO_ROOT}/results/plantcad2"
MODEL_DIR="${REPO_ROOT}/model_outputs/plantcad2"
VENV_DIR="${REPO_ROOT}/.venvs/petal_train"
LOG_DIR="${REPO_ROOT}/logs"

# Anaconda's libstdc++ provides GLIBCXX_3.4.29 required by system-site pandas.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
elif [[ -d /global/software/rocky-8.x86_64/manual/modules/langs/anaconda3/2024.02-1/lib ]]; then
  export LD_LIBRARY_PATH="/global/software/rocky-8.x86_64/manual/modules/langs/anaconda3/2024.02-1/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

mkdir -p "${RESULTS_DIR}" "${MODEL_DIR}" "${LOG_DIR}" "${REPO_ROOT}/hf_cache"
cd "${REPO_ROOT}"

if [[ "${AGGREGATE_ONLY:-0}" == "1" ]]; then
  source "${VENV_DIR}/bin/activate"
  python - <<'PY'
from pathlib import Path
import pandas as pd

repo = Path.home() / "petal-benchmark"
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

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[$(date)] Creating venv at ${VENV_DIR}"
  python3 -m venv --system-site-packages "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install "transformers<5" datasets scikit-learn wandb accelerate peft einops ninja packaging "typing_extensions>=4.12"

# Install Caduceus deps from prebuilt cu118/torch2.3 wheels (do NOT let pip
# pull a newer torch/CUDA stack — that broke the first smoke attempt).
python - <<'PY'
import importlib.util
import subprocess
import sys

def need(mod: str) -> bool:
    return importlib.util.find_spec(mod) is None

wheels = []
if need("causal_conv1d"):
    wheels.append(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/"
        "causal_conv1d-1.4.0+cu118torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
if need("mamba_ssm"):
    wheels.append(
        "https://github.com/state-spaces/mamba/releases/download/v2.2.2/"
        "mamba_ssm-2.2.2+cu118torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
if wheels:
    cmd = [sys.executable, "-m", "pip", "install", "--no-deps", *wheels]
    print("[deps] installing prebuilt wheels:", *wheels, sep="\n  ", flush=True)
    subprocess.check_call(cmd)
else:
    print("[deps] mamba-ssm and causal-conv1d already present", flush=True)

import causal_conv1d  # noqa: F401
import mamba_ssm  # noqa: F401
print("[deps] import ok", flush=True)
PY

export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache"
export TRANSFORMERS_CACHE="${REPO_ROOT}/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1

# Fail fast if the GLIBCXX / pandas issue is still present.
python - <<'PY'
import pandas as pd
import torch
print(f"pandas={pd.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA not available in this job")
PY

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
  --max_length 512 \
  --bf16

echo "[$(date)] DONE ${COMBO_NAME}"
