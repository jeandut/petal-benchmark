#!/usr/bin/env bash
# Install ls-gkm (gkmtrain/gkmpredict) under tools/ls-gkm (Ath smoke baseline ladder).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
INSTALL_DIR="${REPO_ROOT}/tools/ls-gkm"
SRC_DIR="${INSTALL_DIR}/src"
BIN_DIR="${INSTALL_DIR}/bin"

echo "==> ls-gkm install target: ${INSTALL_DIR}"

if command -v gkmtrain >/dev/null 2>&1 && command -v gkmpredict >/dev/null 2>&1; then
  echo "gkmtrain/gkmpredict already on PATH"
  exit 0
fi

mkdir -p "${BIN_DIR}"
if [[ ! -d "${INSTALL_DIR}/.git" ]]; then
  rm -rf "${INSTALL_DIR}"
  echo "Cloning Dongwon-Lee/lsgkm..."
  git clone --depth 1 --branch v0.1.1 https://github.com/Dongwon-Lee/lsgkm.git "${INSTALL_DIR}" || {
    echo "ERROR: git clone failed. Install manually:"
    echo "  git clone https://github.com/Dongwon-Lee/lsgkm.git ${INSTALL_DIR}"
    echo "  cd ${INSTALL_DIR}/src && make && make install"
    exit 1
  }
fi

cd "${SRC_DIR}"
make -j"$(nproc 2>/dev/null || echo 2)"
make install
chmod +x "${BIN_DIR}/gkmtrain" "${BIN_DIR}/gkmpredict"
echo "Installed: ${BIN_DIR}/gkmtrain ${BIN_DIR}/gkmpredict"
echo "Add to PATH: export PATH=${BIN_DIR}:\$PATH"
