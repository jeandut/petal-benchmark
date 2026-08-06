#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2_ath
#SBATCH --account=fc_moilab
#SBATCH --partition=REPLACE_PARTITION
#SBATCH --qos=savio_lowprio
#SBATCH --gres=REPLACE_GRES
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_%j.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_ath_%j.err
#
# ONE job: Ath smoke (AT1G19210 Exp A) then full Ath combos Exp A+B if smoke OK.
# Submit variants:
#   sed 's/REPLACE_PARTITION/savio4_gpu/;s/REPLACE_GRES/gpu:A5000:1/' ... | sbatch
#   sed 's/REPLACE_PARTITION/savio3_gpu/;s/REPLACE_GRES/gpu:GTX2080TI:1/' ... | sbatch
# Keep ONE pending per partition; cancel loser when one starts (scripts/cancel_gpu_loser.sh).

set -eo pipefail
# module activate scripts reference unset vars; disable nounset around loads
set +u
export PETAL_REPO_ROOT=/global/scratch/users/krishijaladi/petal-benchmark
source "${PETAL_REPO_ROOT}/scripts/savio_env.sh"
load_petal_train_modules
cd "${REPO_ROOT}"
activate_petal_train
export PETAL_ALLOW_UNVERIFIED_ENV=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache" HF_HUB_DISABLE_TELEMETRY=1
require_petal_train_smoke
set -u

SMOKE=Ath_AT1G19210
SMOKE_DIR=training_runs/combo_datasets/${SMOKE}
SUMMARY_SMOKE=results/plantcad2/cscore_summary_${SMOKE}.csv
OUT_SMOKE=model_outputs/plantcad2/${SMOKE}

# Skip smoke if already complete
if [[ -s "${SUMMARY_SMOKE}" && -d "${OUT_SMOKE}/cscore_eval_A_train_c4/best_model" ]]; then
  echo "[$(date)] SKIP smoke — outputs exist"
else
  echo "[$(date)] SMOKE ${SMOKE} Exp A fp32"
  python scripts/02b_plantcad2_training.py \
    --mode cscore_eval --dataset_dir "${SMOKE_DIR}" --output_dir "${OUT_SMOKE}" \
    --summary_output "${SUMMARY_SMOKE}" --viz_output "results/plantcad2/viz_${SMOKE}.csv" \
    --combo_name "${SMOKE}" \
    --model_name "${REPO_ROOT}/model_outputs/plantcad2/base_PlantCAD2-Small-l24-d0768" \
    --model_label PlantCAD2-Small --experiments A \
    --batch_size 8 --epochs 3 --learning_rate 1e-5 --max_length 512 --precision fp32
fi

# Full Ath combos (Exp A+B) after smoke
mapfile -t COMBOS < <(awk -F'\t' '$1 ~ /^Ath_/ {print $1}' training_runs/complete_combos.tsv)
mapfile -t DIRS < <(awk -F'\t' '$1 ~ /^Ath_/ {print $2}' training_runs/complete_combos.tsv)
for i in "${!COMBOS[@]}"; do
  C="${COMBOS[$i]}"; D="${DIRS[$i]}"
  SUM=results/plantcad2/cscore_summary_${C}.csv
  OUT=model_outputs/plantcad2/${C}
  if [[ -s "$SUM" && -d "$OUT/cscore_eval_A_train_c4/best_model" ]]; then
    echo "[$(date)] SKIP ${C} — outputs exist"; continue
  fi
  echo "[$(date)] FULL ${C}"
  python scripts/02b_plantcad2_training.py \
    --mode cscore_eval --dataset_dir "$D" --output_dir "$OUT" \
    --summary_output "$SUM" --viz_output "results/plantcad2/viz_${C}.csv" \
    --combo_name "$C" \
    --model_name "${REPO_ROOT}/model_outputs/plantcad2/base_PlantCAD2-Small-l24-d0768" \
    --model_label PlantCAD2-Small --experiments A,B \
    --batch_size 8 --epochs 3 --learning_rate 1e-5 --max_length 512 --precision fp32
done
echo "[$(date)] ALL Ath PlantCAD2 done"
