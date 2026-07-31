#!/usr/bin/env bash
# Canonical PETAL repo root for Savio. Source from job scripts:
#   source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"
#
# Override for testing: PETAL_REPO_ROOT=/path/to/checkout bash scripts/...
if [[ -z "${PETAL_REPO_ROOT:-}" ]]; then
  PETAL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
export PETAL_REPO_ROOT
export REPO_ROOT="${PETAL_REPO_ROOT}"

# System pandas (via --system-site-packages venv) needs Anaconda's libstdc++ on Savio.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
elif [[ -d /global/software/rocky-8.x86_64/manual/modules/langs/anaconda3/2024.02-1/lib ]]; then
  export LD_LIBRARY_PATH="/global/software/rocky-8.x86_64/manual/modules/langs/anaconda3/2024.02-1/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
