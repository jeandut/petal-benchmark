#!/bin/bash
# §2.4 TF modality — Ath↔breadth species similarity (multiDAP panel minus Sbi).
# Preflight estimates node-hours per species; submits one sbatch job per species
# when each estimate is ≤ 24 nh (job wall limit 4 h × 1 node).
#
# Usage:
#   bash scripts/run_sim_tf_ath_breadth.sh              # preflight + maybe submit
#   bash scripts/run_sim_tf_ath_breadth.sh --dry-run  # preflight only
#   SPECIES="Aly Bol" bash scripts/run_sim_tf_ath_breadth.sh
set -euo pipefail

REPO=/global/scratch/users/krishijaladi/petal-benchmark
OUT=$REPO/data/ref/similarity
LOG=$REPO/data/logs/sim_tf_ath_breadth_preflight.md
JOB_SCRIPT=$REPO/scripts/run_sim_tf_ath_breadth_job.sh
NH_CEILING=24
# Calibrated from Ath↔Cru job 36338687: 687,131 query windows in ~3.9 min wall
# (301,843 Ath + 385,288 Cru; HOST 00:43:16 → DONE 00:47:06; log sim_tf_ath_cru_36338687.out)
WINDOWS_PER_NH=10500000

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

if [[ -z "${SPECIES:-}" ]]; then
  SPECIES="Aly Bol Fve Osa Ptr Sly Stu"
fi

ATH_PEAKS=$REPO/data/processed/tf_binding/Ath_peaks_normalized.tsv.gz
if [[ ! -s "$ATH_PEAKS" ]]; then
  echo "ERROR: missing $ATH_PEAKS" >&2
  exit 1
fi

if [[ ! -x "$JOB_SCRIPT" ]]; then
  chmod +x "$JOB_SCRIPT"
fi

count_peaks() {
  local f="$1"
  zcat "$f" | tail -n +2 | wc -l | tr -d ' '
}

N_ATH=$(count_peaks "$ATH_PEAKS")
TS=$(date -u +"%Y-%m-%d %H:%M UTC")

{
  echo "# §2.4 TF Ath↔breadth — preflight"
  echo
  echo "Generated: $TS"
  echo
  echo "## Parameters"
  echo "- Ath peaks: \`$ATH_PEAKS\` (n=$N_ATH)"
  echo "- Species batch: $SPECIES"
  echo "- Per-job NH ceiling: $NH_CEILING (1 node × 4 h wall per species)"
  echo "- Calibration: $WINDOWS_PER_NH query windows per node-hour"
  echo "  - Source: Ath↔Cru job **36338687** (\`data/logs/sim_tf_ath_cru_36338687.out\`)"
  echo "  - 301,843 + 385,288 query windows; wall ~3.9 min (00:43:16 → 00:47:06); 24 cpus"
  echo "- Submission model: **one sbatch job per species** (\`$JOB_SCRIPT\`, \`SPECIES=\$Sp\`)"
  echo
  echo "## Per-species estimate"
  echo
  echo "| Sp | n_peaks | n_query_windows | est_h (bidirectional) | est_nh | submit? |"
  echo "|----|--------:|----------------:|----------------------:|-------:|--------:|"
} > "$LOG"

SUBMIT_LIST=()
BLOCKED_LIST=()

for SP in $SPECIES; do
  PEAKS=$REPO/data/processed/tf_binding/${SP}_peaks_normalized.tsv.gz
  if [[ ! -s "$PEAKS" ]]; then
    echo "ERROR: missing peaks for $SP: $PEAKS" >&2
    exit 1
  fi
  N_SP=$(count_peaks "$PEAKS")
  N_WIN=$((N_ATH + N_SP))
  # Two megablast passes (Ath→Sp, Sp→Ath) on one node; linear in total query windows.
  EST_H=$(python3.9 - <<PY
import math
n=$N_WIN
rate=$WINDOWS_PER_NH
print(f"{max(0.01, 2*n/rate):.4f}")
PY
)
  EST_NH=$EST_H
  if python3.9 - <<PY
est=float("$EST_NH")
ceiling=$NH_CEILING
import sys
sys.exit(0 if est <= ceiling else 1)
PY
  then
    SUBMIT_LIST+=("$SP")
    SUBMIT_FLAG="yes"
  else
    BLOCKED_LIST+=("$SP")
    SUBMIT_FLAG="no"
  fi
  echo "| $SP | $N_SP | $N_WIN | $EST_H | $EST_NH | $SUBMIT_FLAG |" >> "$LOG"
done

{
  echo
  echo "## Batch summary"
  echo "- Species to submit: ${#SUBMIT_LIST[@]} (${SUBMIT_LIST[*]:-none})"
  echo "- Species blocked (> ${NH_CEILING} nh): ${#BLOCKED_LIST[@]} (${BLOCKED_LIST[*]:-none})"
  echo
} >> "$LOG"

if [[ ${#SUBMIT_LIST[@]} -eq 0 ]]; then
  {
    echo "## Submission"
    echo "- **NOT SUBMITTED** — all species exceed ${NH_CEILING} nh ceiling."
  } >> "$LOG"
  echo "BLOCKED: no species under ${NH_CEILING} nh — see $LOG"
  exit 0
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  {
    echo "## Submission"
    echo "- Dry-run: would submit ${#SUBMIT_LIST[@]} jobs (not submitted)."
  } >> "$LOG"
  echo "Dry-run: ${#SUBMIT_LIST[@]} species OK under ceiling — see $LOG"
  exit 0
fi

{
  echo "## Submission"
  echo
  echo "| species | job_id |"
  echo "|---------|--------|"
} >> "$LOG"

JOB_IDS=()
for SP in "${SUBMIT_LIST[@]}"; do
  JOB_ID=$(sbatch --job-name="sim_tf_${SP}" --export=ALL,SPECIES="$SP" "$JOB_SCRIPT" | awk '{print $4}')
  JOB_IDS+=("$JOB_ID")
  echo "| $SP | $JOB_ID |" >> "$LOG"
  echo "Submitted $SP: job $JOB_ID"
done

{
  echo
  echo "Job script: \`$JOB_SCRIPT\`"
} >> "$LOG"

echo "Submitted ${#JOB_IDS[@]} jobs: ${JOB_IDS[*]}"
echo "See $LOG"
