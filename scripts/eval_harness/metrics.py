#!/usr/bin/env python3
"""Evaluation metrics: MCC and AUPRC."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def mcc_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0:
        return 0.0
    return (tp * tn - fp * fn) / denom


def auprc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    pairs = sorted(zip(y_score, y_true), reverse=True)
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.0
    tp = 0
    fp = 0
    precisions: List[float] = []
    recalls: List[float] = []
    for _score, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / n_pos)
    area = 0.0
    for i in range(1, len(recalls)):
        area += (recalls[i] - recalls[i - 1]) * precisions[i]
    return area


def evaluate_scores(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> dict:
    preds = [1 if s >= threshold else 0 for s in y_score]
    return {
        "mcc": mcc_score(y_true, preds),
        "auprc": auprc_score(y_true, y_score),
        "prevalence": sum(y_true) / max(1, len(y_true)),
    }


def evaluate_from_arrays(y_true, y_score, threshold: float = 0.5) -> dict:
    return evaluate_scores(
        [int(x) for x in y_true],
        [float(x) for x in y_score],
        threshold=threshold,
    )
