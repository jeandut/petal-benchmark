#!/usr/bin/env python3
"""Baseline 4: phyloP mean+max from Ath.bw (setting=zero-shot)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.baselines.io import (
    REPO,
    WindowRecord,
    assign_splits,
    load_combo_dataset,
    write_scores,
)

MODEL_NAME = "phylop"
PHYLOP_BW = REPO / "data/ref/phylop/Ath_Cru/phyloP_Ath/Ath.bw"
CHROM_SIZES = REPO / "data/ref/assemblies/Ath/Ath.chrom.sizes"
CORE_CHROMS = [f"Chr{i}" for i in range(1, 6)]


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def verify_bw_coverage(bw_path: Path, chrom_sizes: Dict[str, int]) -> Tuple[bool, List[str]]:
    try:
        import pyBigWig
    except ImportError:
        return False, ["pyBigWig not installed"]

    notes: List[str] = []
    bw = pyBigWig.open(str(bw_path))
    if bw is None:
        return False, [f"Cannot open {bw_path}"]
    try:
        chroms = set(bw.chroms().keys())
        for chrom in CORE_CHROMS:
            if chrom not in chroms:
                notes.append(f"missing chrom {chrom} in bigWig")
                continue
            expected = chrom_sizes.get(chrom)
            if expected and bw.chroms()[chrom] < expected * 0.95:
                notes.append(f"{chrom}: bw length {bw.chroms()[chrom]} < 95% of {expected}")
        ok = not notes
        return ok, notes
    finally:
        bw.close()


def score_region(chrom: str, start: int, end: int, bw_path: Path = PHYLOP_BW) -> Dict[str, float]:
    """Return mean and max phyloP over [start, end) on chrom."""
    import pyBigWig

    bw = pyBigWig.open(str(bw_path))
    if bw is None:
        raise RuntimeError(f"Cannot open {bw_path}")
    try:
        if chrom not in bw.chroms():
            return {"mean": float("nan"), "max": float("nan")}
        vals = bw.values(chrom, max(0, start), end, numpy=True)
        if vals is None or len(vals) == 0:
            return {"mean": float("nan"), "max": float("nan")}
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            return {"mean": float("nan"), "max": float("nan")}
        return {"mean": float(np.mean(finite)), "max": float(np.max(finite))}
    finally:
        bw.close()


def score_records(records: Sequence[WindowRecord], use_max: bool = True) -> Tuple[Optional[List[float]], str]:
    if not PHYLOP_BW.is_file():
        return None, f"BLOCKED: missing {PHYLOP_BW}"

    coord_records = [r for r in records if r.has_coords]
    if not coord_records:
        return None, "SKIP: sequence-only CSV without chrom coords (phyloP needs coordinates)"

    chrom_sizes = load_chrom_sizes(CHROM_SIZES) if CHROM_SIZES.is_file() else {}
    ok, notes = verify_bw_coverage(PHYLOP_BW, chrom_sizes)
    if not ok:
        return None, "BLOCKED: " + "; ".join(notes)

    scores: List[float] = []
    for rec in records:
        if not rec.has_coords:
            scores.append(float("nan"))
            continue
        stats = score_region(rec.chrom, rec.start, rec.end)
        val = stats["max"] if use_max else stats["mean"]
        scores.append(val)

    if all(np.isnan(s) for s in scores if not np.isnan(s) or True):
        finite = [s for s in scores if np.isfinite(s)]
        if not finite:
            return None, "BLOCKED: no finite phyloP scores"
    return scores, "PASS"


def run(records: List[WindowRecord], out_path: Path) -> Tuple[Optional[Path], str]:
    scores, status = score_records(records)
    if scores is None:
        return None, status
    write_scores(out_path, records, scores, MODEL_NAME)
    return out_path, status


def main() -> int:
    parser = argparse.ArgumentParser(description="phyloP baseline scorer")
    parser.add_argument("--combo-dir", type=Path, required=True)
    parser.add_argument("--combo", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = assign_splits(load_combo_dataset(args.combo_dir, args.combo), seed=args.seed)
    out, status = run(records, args.out)
    if out is None:
        print(status)
        return 2
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
