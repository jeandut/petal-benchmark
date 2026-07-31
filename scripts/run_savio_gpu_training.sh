#!/usr/bin/env bash
#SBATCH --job-name=petal_train
#SBATCH --account=co_moilab
#SBATCH --partition=savio4_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_train_%j.log
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_train_%j.err

# The Savio PyTorch module activates conda hooks that reference unset variables,
# so enable nounset only after module loading is complete.
set -eo pipefail
module load gcc/11.4.0
module load ml/pytorch/2.3.1-py3.11.7
set -u

source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"
DATASET_DIR="${REPO_ROOT}/baumgart_datasets"
RUN_ROOT="${REPO_ROOT}/training_runs"
COMBO_ROOT="${RUN_ROOT}/combo_datasets"
RESULTS_DIR="${REPO_ROOT}/results"
MODEL_DIR="${REPO_ROOT}/model_outputs"
VENV_DIR="${REPO_ROOT}/.venvs/petal_train"
LOG_FILE="${REPO_ROOT}/logs/savio_gpu_training.log"

mkdir -p "${RUN_ROOT}" "${COMBO_ROOT}" "${RESULTS_DIR}" "${MODEL_DIR}" "${REPO_ROOT}/logs" "${REPO_ROOT}/hf_cache"
cd "${REPO_ROOT}"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date)] PETAL Savio GPU training started on ${SLURMD_NODENAME:-unknown-node}"
echo "[$(date)] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[$(date)] Creating Python virtualenv at ${VENV_DIR}"
  python3 -m venv --system-site-packages "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install "transformers<5" datasets scikit-learn wandb accelerate

export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/hf_cache"
export TRANSFORMERS_CACHE="${REPO_ROOT}/hf_cache"

python - <<'PY'
import os
from pathlib import Path
from collections import defaultdict

repo = Path(os.environ["REPO_ROOT"])
dataset_dir = repo / "baumgart_datasets"
combo_root = repo / "training_runs" / "combo_datasets"
manifest = repo / "training_runs" / "complete_combos.tsv"
combo_root.mkdir(parents=True, exist_ok=True)

bins_by_combo = defaultdict(dict)
for path in dataset_dir.glob("*_dataset.csv"):
    stem = path.name.replace("_dataset.csv", "")
    parts = stem.split("_")
    if len(parts) != 3:
        continue
    species, tf, bin_name = parts
    if bin_name in {"c1", "c2c3", "c4"}:
        bins_by_combo[(species, tf)][bin_name] = path

rows = []
for (species, tf), bins in sorted(bins_by_combo.items()):
    if set(bins) != {"c1", "c2c3", "c4"}:
        continue
    combo_name = f"{species}_{tf}"
    combo_dir = combo_root / combo_name
    combo_dir.mkdir(parents=True, exist_ok=True)
    for bin_name, source in bins.items():
        link = combo_dir / f"{combo_name}_{bin_name}.csv"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(source.resolve())
    rows.append((combo_name, combo_dir))

if not rows:
    raise SystemExit("No complete c1/c2c3/c4 dataset combinations found.")

with manifest.open("w", encoding="utf-8") as handle:
    for combo_name, combo_dir in rows:
        handle.write(f"{combo_name}\t{combo_dir}\n")

print(f"Wrote manifest with {len(rows)} complete combos: {manifest}")
for combo_name, combo_dir in rows:
    print(combo_name, combo_dir)
PY

while IFS=$'\t' read -r combo_name combo_dir; do
  echo "[$(date)] START training ${combo_name}"
  python scripts/02_colab_training.py \
    --mode cscore_eval \
    --dataset_dir "${combo_dir}" \
    --output_dir "${MODEL_DIR}/${combo_name}" \
    --summary_output "${RESULTS_DIR}/cscore_summary_${combo_name}.csv" \
    --project "PETAL-benchmark-savio" \
    --batch_size 16 \
    --epochs 3 \
    --max_length 512
  echo "[$(date)] DONE training ${combo_name}"
done < "${RUN_ROOT}/complete_combos.tsv"

python - <<'PY'
import os
from pathlib import Path
import pandas as pd

repo = Path(os.environ["REPO_ROOT"])
summary_paths = sorted((repo / "results").glob("cscore_summary_*.csv"))
if not summary_paths:
    raise SystemExit("No per-combo summaries found.")
frames = []
for path in summary_paths:
    df = pd.read_csv(path)
    combo = path.stem.replace("cscore_summary_", "")
    species, tf = combo.split("_", 1)
    df.insert(0, "species", species)
    df.insert(1, "tf", tf)
    frames.append(df)
summary = pd.concat(frames, ignore_index=True)
out = repo / "results" / "cscore_summary_savio.csv"
summary.to_csv(out, index=False)
print(f"Saved combined summary: {out}")
print(summary.to_string(index=False))
PY

echo "[$(date)] PETAL Savio GPU training finished"
