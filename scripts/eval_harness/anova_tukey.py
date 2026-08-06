#!/usr/bin/env python3
"""ANOVA + Tukey HSD across baseline ladder rungs."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

try:
    from scipy import stats
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    HAS_STATS = True
except ImportError:
    HAS_STATS = False


def anova_across_models(
    metric_by_model: Dict[str, Sequence[float]],
    metric_name: str = "mcc",
) -> dict:
    """One-way ANOVA on per-seed metric vectors (equal length required)."""
    if not HAS_STATS:
        return {"status": "SKIP", "reason": "scipy/statsmodels not available"}

    models = list(metric_by_model.keys())
    groups = [np.array(metric_by_model[m], dtype=float) for m in models]
    lengths = {len(g) for g in groups}
    if len(lengths) != 1 or min(lengths) < 2:
        return {"status": "SKIP", "reason": "need >=2 seeds per model with equal counts"}

    f_stat, p_value = stats.f_oneway(*groups)
    stacked_values = np.concatenate(groups)
    stacked_labels = np.concatenate([[m] * len(g) for m, g in zip(models, groups)])
    tukey = pairwise_tukeyhsd(stacked_values, stacked_labels, alpha=0.05)
    return {
        "status": "PASS",
        "metric": metric_name,
        "f_stat": float(f_stat),
        "p_value": float(p_value),
        "tukey_summary": str(tukey),
    }
