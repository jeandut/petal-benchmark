#!/usr/bin/env bash
# One-time conversion: HF pytorch_model.bin -> local model.safetensors.
# Needed because transformers>=~4.50 refuses torch.load on torch<2.6.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
module load gcc/11.4.0 ml/pytorch/2.3.1-py3.11.7
source "${REPO_ROOT}/.venvs/petal_train/bin/activate"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export HF_HOME="${REPO_ROOT}/hf_cache"
python - <<'PY'
from pathlib import Path
import shutil
from huggingface_hub import snapshot_download
import torch
from safetensors.torch import save_file

repo = "kuleshov-group/PlantCAD2-Small-l24-d0768"
out = Path.home() / "petal-benchmark/model_outputs/plantcad2/base_PlantCAD2-Small-l24-d0768"
out.mkdir(parents=True, exist_ok=True)
snap = Path(snapshot_download(repo, allow_patterns=[
    "config.json", "tokenizer*", "special_tokens_map.json",
    "configuration_caduceus.py", "modeling_*.py", "pytorch_model.bin",
]))
for name in [
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "configuration_caduceus.py", "modeling_caduceus.py", "modeling_rcps.py",
]:
    src = snap / name
    if src.exists():
        shutil.copy2(src, out / name)
state = torch.load(snap / "pytorch_model.bin", map_location="cpu")
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
save_file(state, str(out / "model.safetensors"))
print("Wrote", out / "model.safetensors")
PY
