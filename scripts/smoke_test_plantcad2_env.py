#!/usr/bin/env python3
"""Verify the pinned petal_train env: imports, checkpoint load, GPU forward passes."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def repo_root() -> Path:
    return Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[1]))


def default_model_dir() -> Path:
    return repo_root() / "model_outputs/plantcad2/base_PlantCAD2-Small-l24-d0768"


def check_imports() -> None:
    import accelerate  # noqa: F401
    import causal_conv1d  # noqa: F401
    import datasets  # noqa: F401
    import mamba_ssm  # noqa: F401

    print("=== imports ===")
    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}")
        print(f"bf16_supported={torch.cuda.is_bf16_supported()}")
    print(f"transformers={transformers.__version__}")
    print(f"pandas={pd.__version__}")
    print(f"mamba_ssm={mamba_ssm.__version__}")
    print(f"causal_conv1d={causal_conv1d.__version__}")


def sample_sequences(n: int = 4, length: int = 512) -> list[str]:
    rng = np.random.default_rng(42)
    bases = np.array(list("ACGT"))
    return ["".join(bases[rng.integers(0, 4, size=length)]) for _ in range(n)]


def run_forward_passes(model_dir: Path, batch_size: int, max_length: int, bf16: bool) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for PlantCAD2 smoke test (mamba kernels are GPU-only)")

    safetensors = model_dir / "model.safetensors"
    if not safetensors.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {safetensors}")

    print("=== load checkpoint ===")
    print(f"model_dir={model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        num_labels=2,
        trust_remote_code=True,
        problem_type="single_label_classification",
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )
    device = torch.device("cuda")
    dtype = torch.bfloat16 if bf16 and torch.cuda.is_bf16_supported() else torch.float32
    model = model.to(device=device, dtype=dtype)
    model.eval()

    seqs = sample_sequences(n=batch_size, length=max_length)
    enc = tokenizer(
        seqs,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)

    print("=== forward passes ===")
    print(f"dtype={dtype} batch_size={batch_size} seq_len={input_ids.shape[1]}")
    with torch.no_grad():
        for step in range(3):
            logits = model(input_ids=input_ids).logits
            logits_f = logits.float()
            if not torch.isfinite(logits_f).all():
                raise RuntimeError(f"non-finite logits at step {step}: {logits_f}")
            print(
                f"step {step}: logits shape={tuple(logits.shape)} "
                f"mean={logits_f.mean().item():.4f} std={logits_f.std().item():.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--imports_only", action="store_true")
    args = parser.parse_args()

    check_imports()
    if args.imports_only:
        print("imports_only: OK")
        return

    model_dir = args.model_dir or default_model_dir()
    run_forward_passes(model_dir, args.batch_size, args.max_length, args.bf16)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
