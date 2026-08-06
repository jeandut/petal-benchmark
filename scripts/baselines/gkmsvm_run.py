#!/usr/bin/env python3
"""Baseline 3: ls-gkm wrapper (gkmtrain/gkmpredict; setting=probed when available)."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.baselines.io import (
    REPO,
    WindowRecord,
    assign_splits,
    load_combo_dataset,
    train_indices,
    write_scores,
)

MODEL_NAME = "gkmsvm"
TOOLS_BIN = REPO / "tools" / "ls-gkm" / "bin"


def find_lsgkm_binaries() -> Tuple[Optional[Path], Optional[Path]]:
    train = shutil.which("gkmtrain")
    predict = shutil.which("gkmpredict")
    if train and predict:
        return Path(train), Path(predict)
    train_path = TOOLS_BIN / "gkmtrain"
    predict_path = TOOLS_BIN / "gkmpredict"
    if train_path.is_file() and predict_path.is_file() and os.access(train_path, os.X_OK):
        return train_path, predict_path
    return None, None


def write_fasta(path: Path, records: Sequence[WindowRecord], indices: Sequence[int]) -> None:
    with path.open("w") as fh:
        for i in indices:
            rec = records[i]
            seq = (rec.sequence or "").upper()
            fh.write(f">{rec.window_id}\n{seq}\n")


def parse_gkmpredict(path: Path) -> Dict[str, float]:
    """Parse gkmpredict output: sequence_id score label (optional)."""
    scores: Dict[str, float] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) >= 2:
                scores[parts[0]] = float(parts[1])
    return scores


def run_lsgkm(
    gkmtrain: Path,
    gkmpredict: Path,
    pos_fa: Path,
    neg_fa: Path,
    test_fa: Path,
    workdir: Path,
    seed: int,
) -> Dict[str, float]:
    """Train ls-gkm and return test-set scores keyed by window_id."""
    model_prefix = workdir / "model"
    model_file = workdir / "model.model.txt"
    pred_path = workdir / "predictions.txt"
    subprocess.run(
        [
            str(gkmtrain),
            "-t", "2",
            "-l", "11",
            "-k", "6",
            "-d", "3",
            "-r", str(seed),
            str(pos_fa),
            str(neg_fa),
            str(model_prefix),
        ],
        check=True,
        cwd=workdir,
        capture_output=True,
        text=True,
    )
    if not model_file.is_file():
        candidates = list(workdir.glob("model*.model.txt"))
        if not candidates:
            raise FileNotFoundError(f"No model file under {workdir}")
        model_file = candidates[0]
    subprocess.run(
        [str(gkmpredict), str(test_fa), str(model_file), str(pred_path)],
        check=True,
        cwd=workdir,
        capture_output=True,
        text=True,
    )
    return parse_gkmpredict(pred_path)


def fit_predict(
    records: Sequence[WindowRecord],
    seed: int = 42,
) -> Tuple[Optional[List[float]], str]:
    gkmtrain, gkmpredict = find_lsgkm_binaries()
    if gkmtrain is None or gkmpredict is None:
        return None, "BLOCKED: gkmtrain/gkmpredict not found; run scripts/baselines/install_gkmsvm.sh"

    tr = train_indices(records)
    tr_pos = [i for i in tr if records[i].label == 1]
    tr_neg = [i for i in tr if records[i].label == 0]
    if not tr_pos or not tr_neg:
        return None, "BLOCKED: train split lacks both positive and negative windows"

    all_idx = list(range(len(records)))
    with tempfile.TemporaryDirectory(prefix="lsgkm_") as tmp:
        workdir = Path(tmp)
        pos_fa = workdir / "pos_train.fa"
        neg_fa = workdir / "neg_train.fa"
        all_fa = workdir / "all.fa"
        write_fasta(pos_fa, records, tr_pos)
        write_fasta(neg_fa, records, tr_neg)
        write_fasta(all_fa, records, all_idx)
        try:
            score_map = run_lsgkm(gkmtrain, gkmpredict, pos_fa, neg_fa, all_fa, workdir, seed)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            return None, f"BLOCKED: ls-gkm failed ({exc})"

    raw_scores: List[float] = []
    for rec in records:
        if rec.window_id not in score_map:
            return None, f"BLOCKED: missing score for {rec.window_id}"
        raw_scores.append(score_map[rec.window_id])

    probs = 1.0 / (1.0 + np.exp(-np.array(raw_scores, dtype=np.float64)))
    return probs.tolist(), "PASS"


def run(records: List[WindowRecord], out_path: Path, seed: int = 42) -> Tuple[Optional[Path], str]:
    scores, status = fit_predict(records, seed=seed)
    if scores is None:
        return None, status
    write_scores(out_path, records, scores, MODEL_NAME)
    return out_path, status


def main() -> int:
    parser = argparse.ArgumentParser(description="ls-gkm baseline wrapper")
    parser.add_argument("--combo-dir", type=Path, required=True)
    parser.add_argument("--combo", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = assign_splits(load_combo_dataset(args.combo_dir, args.combo), seed=args.seed)
    out, status = run(records, args.out, seed=args.seed)
    if out is None:
        print(status)
        return 2
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
