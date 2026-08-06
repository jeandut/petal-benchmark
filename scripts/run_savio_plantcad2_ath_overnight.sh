#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2_ath
#SBATCH --account=fc_moilab
#SBATCH --partition=savio4_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_%j.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_%j.err
#
# SINGLE overnight job: Ath smoke (AT1G19210 Exp A) then all 6 Ath combos Exp A+B.
# Submit: sbatch scripts/run_savio_plantcad2_ath_overnight.sh

set -eo pipefail
set +u
export PETAL_REPO_ROOT=/global/scratch/users/krishijaladi/petal-benchmark
source "${PETAL_REPO_ROOT}/scripts/savio_env.sh"
load_petal_train_modules
cd "${REPO_ROOT}"
activate_petal_train
export PETAL_ALLOW_UNVERIFIED_ENV=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
# Load WANDB_API_KEY from .env if present (needed for later login-node sync; offline train still OK)
set -a; [[ -f "${REPO_ROOT}/.env" ]] && source "${REPO_ROOT}/.env"; set +a
export WANDB_MODE=offline   # re-force after .env in case .env overrides
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1
require_petal_train_smoke
set -u

MODEL="${REPO_ROOT}/model_outputs/plantcad2/base_PlantCAD2-Small-l24-d0768"
mkdir -p results/plantcad2 model_outputs/plantcad2 data/logs logs

GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
TORCH_INFO="$(python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')")"
{
  echo "# petal_train overnight freeze job=${SLURM_JOB_ID:-local}"
  echo "# created=$(date -Iseconds) host=$(hostname) git=${GIT_SHA}"
  echo "# torch=${TORCH_INFO}"
  echo "# cli=fp32 lr=1e-5 epochs=3 batch=8 smoke=A then full=A,B"
  pip freeze | sort
} > "data/logs/petal_train_env_freeze_job_${SLURM_JOB_ID:-local}.txt"

echo "[$(date -Is)] START overnight Ath PlantCAD2 host=$(hostname) cuda=${CUDA_VISIBLE_DEVICES:-unset}"

# --- Smoke: AT1G19210 Exp A only (must succeed) ---
SMOKE=Ath_AT1G19210
SMOKE_DIR=training_runs/combo_datasets/${SMOKE}
SUMMARY_SMOKE=results/plantcad2/cscore_summary_${SMOKE}_smokeA.csv
OUT_SMOKE=model_outputs/plantcad2/${SMOKE}_smokeA

echo "[$(date -Is)] SMOKE ${SMOKE} Exp A"
python scripts/02b_plantcad2_training.py \
  --mode cscore_eval \
  --dataset_dir "${SMOKE_DIR}" \
  --output_dir "${OUT_SMOKE}" \
  --summary_output "${SUMMARY_SMOKE}" \
  --viz_output "results/plantcad2/viz_${SMOKE}_smokeA.csv" \
  --combo_name "${SMOKE}" \
  --model_name "${MODEL}" \
  --model_label PlantCAD2-Small \
  --experiments A \
  --batch_size 8 \
  --epochs 3 \
  --learning_rate 1e-5 \
  --max_length 512 \
  --precision fp32

if [[ ! -s "${SUMMARY_SMOKE}" ]]; then
  echo "[$(date -Is)] FATAL: smoke summary missing — aborting full fine-tunes"
  exit 1
fi
# Fail smoke if all auprc are NaN
python - <<PY
import pandas as pd, sys
df = pd.read_csv("${SUMMARY_SMOKE}")
ok = df["auprc"].notna().any() if "auprc" in df.columns else False
print(df.to_string())
sys.exit(0 if ok else 1)
PY
echo "[$(date -Is)] SMOKE PASS — proceeding to full Ath fine-tunes"

# --- Full: all 6 Ath combos, Exp A+B ---
mapfile -t COMBOS < <(awk -F'\t' '$1 ~ /^Ath_/ {print $1}' training_runs/complete_combos.tsv)
mapfile -t DIRS < <(awk -F'\t' '$1 ~ /^Ath_/ {print $2}' training_runs/complete_combos.tsv)

for i in "${!COMBOS[@]}"; do
  C="${COMBOS[$i]}"
  D="${DIRS[$i]}"
  SUM="results/plantcad2/cscore_summary_${C}.csv"
  OUT="model_outputs/plantcad2/${C}"
  # Skip only if both Exp A and Exp B checkpoints exist
  if [[ -d "${OUT}/cscore_eval_A_train_c4/best_model" && -d "${OUT}/cscore_eval_B_train_combined/best_model" && -s "${SUM}" ]]; then
    echo "[$(date -Is)] SKIP ${C} — full A+B outputs exist"
    continue
  fi
  echo "[$(date -Is)] FULL ${C} Exp A,B"
  python scripts/02b_plantcad2_training.py \
    --mode cscore_eval \
    --dataset_dir "${D}" \
    --output_dir "${OUT}" \
    --summary_output "${SUM}" \
    --viz_output "results/plantcad2/viz_${C}.csv" \
    --combo_name "${C}" \
    --model_name "${MODEL}" \
    --model_label PlantCAD2-Small \
    --experiments A,B \
    --batch_size 8 \
    --epochs 3 \
    --learning_rate 1e-5 \
    --max_length 512 \
    --precision fp32
done

# Aggregate
python - <<'PY'
from pathlib import Path
import pandas as pd
results = Path("results/plantcad2")
frames = []
for p in sorted(results.glob("cscore_summary_Ath_*.csv")):
    if "_smokeA" in p.name:
        continue
    frames.append(pd.read_csv(p))
if not frames:
    raise SystemExit("No Ath full summaries to aggregate")
out = results / "cscore_summary_plantcad2_Ath.csv"
pd.concat(frames, ignore_index=True).to_csv(out, index=False)
print(f"Wrote {out} ({sum(len(f) for f in frames)} rows)")
PY

echo "[$(date -Is)] ALL Ath PlantCAD2 DONE"
ls -lh results/plantcad2/cscore_summary_Ath_*.csv results/plantcad2/cscore_summary_plantcad2_Ath.csv
