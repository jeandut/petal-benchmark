#!/usr/bin/env python3
"""Multi-seed eval runner: mean + spread across seeds."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np

from scripts.eval_harness.metrics import evaluate_scores
from scripts.eval_harness.settings import setting_for_model


def run_multi_seed(
    score_fn: Callable[[int], Sequence[float]],
    labels: Sequence[int],
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    model: str = "unknown",
) -> Dict:
    """Run score_fn(seed) and aggregate MCC/AUPRC across seeds."""
    mccs: List[float] = []
    auprcs: List[float] = []
    per_seed: List[dict] = []
    for seed in seeds:
        scores = list(score_fn(seed))
        metrics = evaluate_scores(labels, scores)
        mccs.append(metrics["mcc"])
        auprcs.append(metrics["auprc"])
        per_seed.append({"seed": seed, **metrics, "model": model, "setting": setting_for_model(model)})
    return {
        "model": model,
        "setting": setting_for_model(model),
        "seeds": list(seeds),
        "mcc_mean": float(np.mean(mccs)),
        "mcc_std": float(np.std(mccs)),
        "auprc_mean": float(np.mean(auprcs)),
        "auprc_std": float(np.std(auprcs)),
        "per_seed": per_seed,
    }


def write_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
