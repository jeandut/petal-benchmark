#!/usr/bin/env python3
"""Baseline 1: GC content + logistic regression (setting=probed)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.baselines.io import (
    WindowRecord,
    assign_splits,
    load_combo_dataset,
    load_windows,
    train_indices,
    write_scores,
)

MODEL_NAME = "gc_logit"


def gc_features(records: Sequence[WindowRecord]) -> np.ndarray:
    return np.array([[r.gc_fraction()] for r in records], dtype=np.float64)


def fit_predict(
    records: Sequence[WindowRecord],
    seed: int = 42,
) -> List[float]:
    X = gc_features(records)
    y = np.array([r.label for r in records])
    tr = train_indices(records)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr])
    clf = LogisticRegression(max_iter=500, random_state=seed, class_weight="balanced")
    clf.fit(X_tr, y[tr])
    X_all = scaler.transform(X)
    probs = clf.predict_proba(X_all)[:, 1]
    return probs.tolist()


def run(
    records: List[WindowRecord],
    out_path: Path,
    seed: int = 42,
) -> Path:
    scores = fit_predict(records, seed=seed)
    write_scores(out_path, records, scores, MODEL_NAME)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="GC + logistic regression baseline")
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
