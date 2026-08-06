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

PETAL_TRAIN_VENV="${REPO_ROOT}/.venvs/petal_train"

# System pandas (via --system-site-packages venv) needs Anaconda's libstdc++ on Savio.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
elif [[ -d /global/software/rocky-8.x86_64/manual/modules/langs/anaconda3/2024.02-1/lib ]]; then
  export LD_LIBRARY_PATH="/global/software/rocky-8.x86_64/manual/modules/langs/anaconda3/2024.02-1/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

load_petal_train_modules() {
  module load gcc/11.4.0
  module load ml/pytorch/2.3.1-py3.11.7
}

activate_petal_train() {
  if [[ ! -f "${PETAL_TRAIN_VENV}/bin/activate" ]]; then
    echo "ERROR: petal_train venv missing at ${PETAL_TRAIN_VENV}" >&2
    echo "Run: bash scripts/setup_petal_train_env.sh" >&2
    exit 1
  fi
  if [[ ! -f "${PETAL_TRAIN_VENV}/ENVIRONMENT.lock" ]]; then
    echo "ERROR: env not installed (missing ${PETAL_TRAIN_VENV}/ENVIRONMENT.lock)" >&2
    echo "Run: bash scripts/setup_petal_train_env.sh" >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "${PETAL_TRAIN_VENV}/bin/activate"
  # Prevent ~/.local from shadowing venv packages (broke wandb/click on job 36434803).
  export PYTHONNOUSERSITE=1
  # Repo root on path for `import scripts.*`; drop any prior PYTHONPATH pollution.
  export PYTHONPATH="${REPO_ROOT}"
}

require_petal_train_smoke() {
  if [[ ! -f "${PETAL_TRAIN_VENV}/SMOKE_TEST_PASSED" ]]; then
    echo "WARNING: GPU smoke test not recorded (missing ${PETAL_TRAIN_VENV}/SMOKE_TEST_PASSED)" >&2
    echo "Submit: sbatch scripts/run_smoke_test_plantcad2.sh" >&2
    if [[ "${PETAL_ALLOW_UNVERIFIED_ENV:-0}" != "1" ]]; then
      exit 1
    fi
  fi
}
