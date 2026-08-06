#!/usr/bin/env bash
# One-time (re-runnable) setup for the pinned PETAL Savio training venv.
# Run on a login node:
#   bash scripts/setup_petal_train_env.sh
set -eo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"

module load gcc/11.4.0
module load ml/pytorch/2.3.1-py3.11.7
set -u

VENV_DIR="${REPO_ROOT}/.venvs/petal_train"
STAMP="${VENV_DIR}/ENVIRONMENT.lock"
REQ="${REPO_ROOT}/requirements-savio-petal-train.txt"

CAUSAL_CONV1D_WHEEL="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/causal_conv1d-1.4.0+cu118torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
MAMBA_SSM_WHEEL="https://github.com/state-spaces/mamba/releases/download/v2.2.2/mamba_ssm-2.2.2+cu118torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"

echo "[$(date)] Setting up petal_train venv at ${VENV_DIR}"

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv --system-site-packages "${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
export PIP_REQUIRE_VIRTUALENV=1

"${VENV_PY}" -m pip install --upgrade "pip<26.2"
"${VENV_PY}" -m pip install -r "${REQ}"
"${VENV_PY}" -m pip install --no-deps "${CAUSAL_CONV1D_WHEEL}" "${MAMBA_SSM_WHEEL}"

"${VENV_PY}" - <<'PY'
import importlib
import sys

mods = ["pandas", "torch", "transformers", "datasets", "accelerate", "causal_conv1d", "mamba_ssm"]
for mod in mods:
    importlib.import_module(mod)
print("import ok:", ", ".join(mods))
print(f"torch={__import__('torch').__version__} cuda_available={__import__('torch').cuda.is_available()}")
print(f"transformers={__import__('transformers').__version__}")
print(f"pandas={__import__('pandas').__version__}")
PY

{
  echo "# PETAL Savio petal_train environment"
  echo "# created: $(date -Iseconds)"
  echo "# host: $(hostname)"
  echo "# modules: gcc/11.4.0 ml/pytorch/2.3.1-py3.11.7"
  echo "# mamba wheels: required for PlantCAD2 (no Python fallback in modeling_caduceus.py)"
  "${VENV_PY}" -m pip freeze | sort
} > "${STAMP}"

echo "[$(date)] Wrote ${STAMP}"
echo "[$(date)] Next: sbatch scripts/run_smoke_test_plantcad2.sh"
