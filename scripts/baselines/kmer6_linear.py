#!/usr/bin/env python3
"""Baseline 2: normalized 6-mer counts + logistic regression (setting=probed)."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.baselines.io import (
    WindowRecord,
    assign_splits,
    load_combo_dataset,
    train_indices,
    write_scores,
)

MODEL_NAME = "kmer6_linear"
KMER_K = 6
BASES = "ACGT"
KMER_INDEX = {"".join(p): i for i, p in enumerate(product(BASES, repeat=KMER_K))}


def kmer_vector(seq: str) -> np.ndarray:
    vec = np.zeros(len(KMER_INDEX), dtype=np.float64)
    s = "".join(b for b in seq.upper() if b in BASES)
    if len(s) < KMER_K:
        return vec
    for i in range(len(s) - KMER_K + 1):
        mer = s[i : i + KMER_K]
        if mer in KMER_INDEX:
            vec[KMER_INDEX[mer]] += 1.0
    total = vec.sum()
    if total > 0:
        vec /= total
    return vec


def kmer_features(records: Sequence[WindowRecord]) -> np.ndarray:
    return np.vstack([kmer_vector(r.sequence or "") for r in records])


def fit_predict(records: Sequence[WindowRecord], seed: int = 42) -> List[float]:
    X = kmer_features(records)
    y = np.array([r.label for r in records])
    tr = train_indices(records)
    clf = LogisticRegression(
        max_iter=1000,
        random_state=seed,
        class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(X[tr], y[tr])
    probs = clf.predict_proba(X)[:, 1]
    return probs.tolist()


def run(records: List[WindowRecord], out_path: Path, seed: int = 42) -> Path:
    scores = fit_predict(records, seed=seed)
    write_scores(out_path, records, scores, MODEL_NAME)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="6-mer + logistic regression baseline")
    parser.add_argument("--combo-dir", type=Path, required=True)
    parser.add_argument("--combo", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = assign_splits(load_combo_dataset(args.combo_dir, args.combo), seed=args.seed)
    run(records, args.out, seed=args.seed)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
