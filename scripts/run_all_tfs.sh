#!/usr/bin/env bash
set -uo pipefail

if command -v module &>/dev/null; then
  module load python/3.11.6-gcc-11.4.0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_DIR}/build_datasets.log"
OUTPUT_DIR="${REPO_ROOT}/baumgart_datasets"
GENOME_DIR="${REPO_ROOT}/my_genomes"
CHROM_SIZES_DIR="${REPO_ROOT}/chrom_sizes"
BEDTOOLS="${REPO_ROOT}/bedtools"
GC_SCRIPT_DIR="${REPO_ROOT}/raw_data/cscore_pipeline/bpnet_kundajelab_vendored"
TSV_10="${HOME}/raw_data/GSE299028_SupplementalDataFile2_10_plants_filtered_annotated_peaks_with_cscores.tsv"
TF10_LIST="${LOG_DIR}/tf_ids_10plant.txt"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

declare -a TF_IDS=("AT1G18330" "AT1G19210" "AT3G10113" "AT3G01970" "AT3G04070" "AT5G52660")
declare -A TF_FAMILY=(
  ["AT1G18330"]="bZIP"
  ["AT1G19210"]="ERF_AP2"
  ["AT3G10113"]="MYB"
  ["AT3G01970"]="WRKY"
  ["AT3G04070"]="NAC"
  ["AT5G52660"]="HD_ZIP"
)
declare -a SPECIES_4=("Cru" "Ath" "Aly" "Bol")
declare -a SPECIES_10=("Osa" "Ptr" "Sly" "Stu" "Sbi")
declare -a SUMMARY_ROWS=()

timestamp() {
  date "+%Y-%m-%d %H:%M:%S"
}

all_outputs_exist() {
  local tf="$1"
  local species="$2"
  [[ -f "${OUTPUT_DIR}/${species}_${tf}_c1_dataset.csv" \
    && -f "${OUTPUT_DIR}/${species}_${tf}_c2c3_dataset.csv" \
    && -f "${OUTPUT_DIR}/${species}_${tf}_c4_dataset.csv" ]]
}

record_summary() {
  local tf="$1"
  local family="$2"
  local species="$3"
  local cohort="$4"
  local status="$5"
  SUMMARY_ROWS+=("${tf}|${family}|${species}|${cohort}|${status}")
}

prepare_10plant_tf_list() {
  if [[ -f "$TF10_LIST" ]]; then
    return 0
  fi
  echo "[$(timestamp)] Building 10-plant TF presence cache: ${TF10_LIST}"
  python3 - "$TSV_10" "$TF10_LIST" <<'PY'
import sys
from pathlib import Path
import pandas as pd

tsv = Path(sys.argv[1])
out = Path(sys.argv[2])
if not tsv.exists():
    raise SystemExit(f"Missing 10-plant TSV: {tsv}")
tfs = set()
for chunk in pd.read_csv(tsv, sep="\t", usecols=["tf"], chunksize=500000):
    tfs.update(chunk["tf"].dropna().astype(str).unique())
out.write_text("\n".join(sorted(tfs)) + "\n", encoding="utf-8")
PY
}

tf_exists_in_10plant() {
  local tf="$1"
  grep -qx "$tf" "$TF10_LIST"
}

run_one() {
  local tf="$1"
  local species="$2"
  local cohort="$3"
  local family="${TF_FAMILY[$tf]}"
  local min_peaks="100"
  if [[ "$tf" == "AT3G04070" ]]; then
    min_peaks="200"
  fi

  if all_outputs_exist "$tf" "$species"; then
    echo "[$(timestamp)] SKIP complete ${tf} (${family}) ${species}"
    record_summary "$tf" "$family" "$species" "$cohort" "skipped_complete"
    return 0
  fi

  echo "[$(timestamp)] START ${tf} (${family}) ${species} cohort=${cohort} min_peaks=${min_peaks}"
  python3 "${REPO_ROOT}/scripts/build_cscore_datasets.py" \
    --tf "$tf" \
    --species "$species" \
    --genome_dir "$GENOME_DIR" \
    --chrom_sizes_dir "$CHROM_SIZES_DIR" \
    --bedtools "$BEDTOOLS" \
    --gc_script_dir "$GC_SCRIPT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --min_peaks "$min_peaks" \
    --logfile "$LOG_FILE"
  local exit_code=$?

  if [[ "$exit_code" -eq 0 ]]; then
    echo "[$(timestamp)] DONE ${tf} (${family}) ${species}"
    record_summary "$tf" "$family" "$species" "$cohort" "done"
  else
    echo "[$(timestamp)] FAILED ${tf} (${family}) ${species} exit_code=${exit_code}"
    record_summary "$tf" "$family" "$species" "$cohort" "failed_${exit_code}"
  fi
  return "$exit_code"
}

echo "[$(timestamp)] PETAL dataset build started"
prepare_10plant_tf_list

failures=0

for tf in "${TF_IDS[@]}"; do
  for species in "${SPECIES_4[@]}"; do
    run_one "$tf" "$species" "4species"
    rc=$?
    if [[ "$rc" -ne 0 ]]; then
      failures=$((failures + 1))
    fi
  done
done

for tf in "${TF_IDS[@]}"; do
  if ! tf_exists_in_10plant "$tf"; then
    for species in "${SPECIES_10[@]}"; do
      echo "[$(timestamp)] SKIP ${tf} (${TF_FAMILY[$tf]}) ${species}: TF absent from 10-plant TSV"
      record_summary "$tf" "${TF_FAMILY[$tf]}" "$species" "10plant" "skipped_absent_10plant"
    done
    continue
  fi
  for species in "${SPECIES_10[@]}"; do
    run_one "$tf" "$species" "10plant"
    rc=$?
    if [[ "$rc" -ne 0 ]]; then
      failures=$((failures + 1))
    fi
  done
done

echo
echo "========== PETAL BUILD SUMMARY =========="
printf "%-10s %-8s %-8s %-10s %-24s\n" "TF" "FAMILY" "SPECIES" "COHORT" "STATUS"
for row in "${SUMMARY_ROWS[@]}"; do
  IFS='|' read -r tf family species cohort status <<< "$row"
  printf "%-10s %-8s %-8s %-10s %-24s\n" "$tf" "$family" "$species" "$cohort" "$status"
done

if [[ "$failures" -gt 0 ]]; then
  echo "[$(timestamp)] PETAL dataset build completed with ${failures} failed combination(s)"
  exit 1
fi

echo "[$(timestamp)] PETAL dataset build completed successfully"
