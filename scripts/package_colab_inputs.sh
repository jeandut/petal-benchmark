#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"
PACKAGE_DIR="${REPO_ROOT}/colab_upload/petal-benchmark"
DATASET_OUT="${PACKAGE_DIR}/baumgart_datasets"
RESULTS_OUT="${PACKAGE_DIR}/results"
LOG_FILE="${REPO_ROOT}/logs/package_colab_inputs.log"
ARCHIVE="${REPO_ROOT}/colab_upload/petal_colab_inputs.tar.gz"

mkdir -p "${REPO_ROOT}/logs"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date)] Packaging PETAL Colab inputs"
rm -rf "${REPO_ROOT}/colab_upload"
mkdir -p "${DATASET_OUT}" "${RESULTS_OUT}" "${PACKAGE_DIR}/scripts"

python3 - <<'PY'
import os
from pathlib import Path
from collections import defaultdict
import shutil

repo = Path(os.environ["REPO_ROOT"])
source = repo / "baumgart_datasets"
dest = repo / "colab_upload" / "petal-benchmark" / "baumgart_datasets"

bins_by_combo = defaultdict(dict)
for path in source.glob("*_dataset.csv"):
    parts = path.name.replace("_dataset.csv", "").split("_")
    if len(parts) != 3:
        continue
    species, tf, bin_name = parts
    if bin_name in {"c1", "c2c3", "c4"}:
        bins_by_combo[(species, tf)][bin_name] = path

complete = []
for combo, bins in sorted(bins_by_combo.items()):
    if set(bins) == {"c1", "c2c3", "c4"}:
        complete.append((combo, bins))

if not complete:
    raise SystemExit("No complete c1/c2c3/c4 dataset combinations found.")

for (_species, _tf), bins in complete:
    for path in bins.values():
        shutil.copy2(path, dest / path.name)

print(f"Copied {len(complete)} complete TF/species combinations")
for (species, tf), _bins in complete:
    print(f"  {species} {tf}")
PY

cp "${REPO_ROOT}/scripts/petal_colab_training.ipynb" "${PACKAGE_DIR}/scripts/"
cp "${REPO_ROOT}/DOWNLOAD_AND_RUN.md" "${PACKAGE_DIR}/"

tar -C "${REPO_ROOT}/colab_upload" -czf "${ARCHIVE}" petal-benchmark

echo "[$(date)] Wrote archive: ${ARCHIVE}"
du -h "${ARCHIVE}"
