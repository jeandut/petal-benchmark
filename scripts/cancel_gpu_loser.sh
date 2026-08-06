#!/usr/bin/env bash
# When one of JOB_A / JOB_B starts running, cancel the other.
# Usage: JOB_A=36427204 JOB_B=36430594 bash scripts/cancel_gpu_loser.sh
set -euo pipefail
A="${JOB_A:?}"; B="${JOB_B:?}"
LOG="${LOG:-/global/scratch/users/krishijaladi/petal-benchmark/data/logs/gpu_loser_watch.log}"
echo "[$(date -Is)] watching A=$A B=$B" | tee -a "$LOG"
while true; do
  sa=$(squeue -j "$A" -h -o '%T' 2>/dev/null || echo GONE)
  sb=$(squeue -j "$B" -h -o '%T' 2>/dev/null || echo GONE)
  echo "[$(date -Is)] A=$sa B=$sb" >> "$LOG"
  if [[ "$sa" == RUNNING ]]; then
    if [[ "$sb" == PENDING || "$sb" == RUNNING ]]; then
      echo "[$(date -Is)] A running — cancelling B=$B" | tee -a "$LOG"
      scancel "$B" || true
    fi
    exit 0
  fi
  if [[ "$sb" == RUNNING ]]; then
    if [[ "$sa" == PENDING || "$sa" == RUNNING ]]; then
      echo "[$(date -Is)] B running — cancelling A=$A" | tee -a "$LOG"
      scancel "$A" || true
    fi
    exit 0
  fi
  if [[ "$sa" == GONE && "$sb" == GONE ]]; then
    echo "[$(date -Is)] both gone" | tee -a "$LOG"; exit 0
  fi
  sleep 60
done
