#!/usr/bin/env bash
# Re-point combo_datasets symlinks at scratch baumgart_datasets and refresh the manifest.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"

COMBO_ROOT="${REPO_ROOT}/training_runs/combo_datasets"
BAUMGART="${REPO_ROOT}/baumgart_datasets"
MANIFEST="${REPO_ROOT}/training_runs/complete_combos.tsv"

mkdir -p "${COMBO_ROOT}"

mapfile -t COMBOS < <(
  python3 - <<'PY'
from collections import defaultdict
from pathlib import Path
import os

repo = Path(os.environ["REPO_ROOT"])
source = repo / "baumgart_datasets"
bins_by_combo = defaultdict(dict)
for path in sorted(source.glob("*_dataset.csv")):
    stem = path.name.replace("_dataset.csv", "")
    parts = stem.split("_")
    if len(parts) != 3:
        continue
    species, tf, bin_name = parts
    if bin_name in {"c1", "c2c3", "c4"}:
        bins_by_combo[(species, tf)][bin_name] = path

for (species, tf), bins in sorted(bins_by_combo.items()):
    if set(bins) == {"c1", "c2c3", "c4"}:
        print(f"{species}_{tf}")
PY
)

if ((${#COMBOS[@]} != 12)); then
  echo "ERROR: expected 12 complete combos, found ${#COMBOS[@]}"
  exit 1
fi

: > "${MANIFEST}"
for combo in "${COMBOS[@]}"; do
  combo_dir="${COMBO_ROOT}/${combo}"
  mkdir -p "${combo_dir}"
  for bin in c1 c2c3 c4; do
    target="${BAUMGART}/${combo}_${bin}_dataset.csv"
    link="${combo_dir}/${combo}_${bin}.csv"
    if [[ ! -f "${target}" ]]; then
      echo "ERROR: missing ${target}"
      exit 1
    fi
    ln -sfn "${target}" "${link}"
  done
  printf '%s\t%s\n' "${combo}" "${combo_dir}" >> "${MANIFEST}"
done

echo "Wrote ${MANIFEST} with ${#COMBOS[@]} combos"
cat "${MANIFEST}"
