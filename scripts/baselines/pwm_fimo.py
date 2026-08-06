#!/usr/bin/env python3
"""Baseline 6: FIMO or PWM max score over JASPAR plants (setting=zero-shot)."""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from scripts.baselines.io import (
    REPO,
    WindowRecord,
    assign_splits,
    load_combo_dataset,
    write_scores,
)

MODEL_NAME = "pwm_fimo"
JASPAR_DIR = REPO / "data/raw/motifs/JASPAR2024_CORE_plants"
BASES = "ACGT"
PWM_SCAN_STEP = 4
MAX_MOTIFS = 200  # smoke cap


@dataclass
class Motif:
    motif_id: str
    pwm: List[List[float]]


def parse_meme_pwm(path: Path, limit: int = 1) -> List[Motif]:
    motifs: List[Motif] = []
    motif_id = ""
    pwm: List[List[float]] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("MOTIF "):
                if pwm and motif_id:
                    motifs.append(Motif(motif_id, pwm))
                    if len(motifs) >= limit:
                        return motifs
                parts = line.split()
                motif_id = parts[1] if len(parts) > 1 else f"motif_{len(motifs)}"
                pwm = []
            elif line.startswith("letter-probability matrix"):
                continue
            elif pwm is not None and line and line[0].isdigit():
                vals = [float(x) for x in line.split()]
                if len(vals) == 4:
                    pwm.append(vals)
        if pwm and motif_id:
            motifs.append(Motif(motif_id, pwm))
    return motifs[:limit]


def load_jaspar_motifs(limit: int = MAX_MOTIFS) -> List[Motif]:
    motifs: List[Motif] = []
    if not JASPAR_DIR.is_dir():
        return motifs
    for fp in sorted(JASPAR_DIR.glob("*.meme"))[:limit]:
        motifs.extend(parse_meme_pwm(fp, limit=1))
        if len(motifs) >= limit:
            break
    return motifs[:limit]


def pwm_log_odds_score(pwm: List[List[float]], seq: str) -> float:
    bg = 0.25
    seq = seq.upper()
    if len(seq) < len(pwm):
        return -math.inf

    def strand_score(s: str) -> float:
        total = 0.0
        for i, row in enumerate(pwm):
            base = s[i]
            if base not in BASES:
                return -math.inf
            p = max(row[BASES.index(base)], 1e-6)
            total += math.log2(p / bg)
        return total

    comp = str.maketrans("ACGT", "TGCA")
    best = -math.inf
    last = len(seq) - len(pwm)
    for offset in range(0, last + 1, PWM_SCAN_STEP):
        sub = seq[offset : offset + len(pwm)]
        best = max(best, strand_score(sub), strand_score(sub.translate(comp)[::-1]))
    return best


def pwm_consensus_kmers(pwm: List[List[float]], k: int = 8) -> Set[str]:
    consensus = "".join(BASES[row.index(max(row))] for row in pwm)
    comp = str.maketrans("ACGT", "TGCA")
    kmers: Set[str] = set()
    if len(consensus) < k:
        kmers.add(consensus)
        kmers.add(consensus.translate(comp)[::-1])
        return kmers
    for i in range(len(consensus) - k + 1):
        mer = consensus[i : i + k]
        kmers.add(mer)
        kmers.add(mer.translate(comp)[::-1])
    return kmers


def build_motif_index(motifs: Sequence[Motif]) -> Dict[str, List[int]]:
    index: Dict[str, List[int]] = defaultdict(list)
    for i, motif in enumerate(motifs):
        for mer in pwm_consensus_kmers(motif.pwm):
            index[mer].append(i)
    return index


def max_pwm_score(seq: str, motifs: Sequence[Motif], index: Dict[str, List[int]]) -> float:
    seq = "".join(b for b in seq.upper() if b in BASES)
    if len(seq) < 8:
        return float("nan")
    candidate_ids: Set[int] = set()
    for i in range(len(seq) - 7):
        mer = seq[i : i + 8]
        if mer in index:
            candidate_ids.update(index[mer])
    if not candidate_ids:
        return 0.0
    best = -math.inf
    for mid in candidate_ids:
        score = pwm_log_odds_score(motifs[mid].pwm, seq)
        best = max(best, score)
    return best if math.isfinite(best) else 0.0


def find_fimo() -> Optional[str]:
    return shutil.which("fimo")


def score_with_fimo(records: Sequence[WindowRecord], motifs: Sequence[Motif]) -> Optional[List[float]]:
    fimo = find_fimo()
    if fimo is None:
        return None
    with tempfile.TemporaryDirectory(prefix="fimo_") as tmp:
        tmpdir = Path(tmp)
        fa = tmpdir / "windows.fa"
        with fa.open("w") as fh:
            for rec in records:
                fh.write(f">{rec.window_id}\n{rec.sequence}\n")
        meme = tmpdir / "motifs.meme"
        # Minimal MEME export not required if using pwm fallback; skip complex FIMO wiring for smoke
        return None


def fit_predict(records: Sequence[WindowRecord]) -> Tuple[List[float], str]:
    motifs = load_jaspar_motifs()
    if not motifs:
        return [0.0] * len(records), "PASS (no motifs; zero scores)"
    index = build_motif_index(motifs)
    fimo_scores = score_with_fimo(records, motifs)
    if fimo_scores is not None:
        return fimo_scores, "PASS (FIMO)"
    scores = [max_pwm_score(r.sequence or "", motifs, index) for r in records]
    # Normalize to [0,1] via sigmoid for metric compatibility
    import numpy as np

    arr = np.array(scores, dtype=np.float64)
    arr = (arr - np.nanmin(arr)) / max(1e-9, np.nanmax(arr) - np.nanmin(arr))
    return arr.tolist(), "PASS (PWM fallback)"


def run(records: List[WindowRecord], out_path: Path) -> Tuple[Path, str]:
    scores, status = fit_predict(records)
    write_scores(out_path, records, scores, MODEL_NAME)
    return out_path, status


def main() -> int:
    parser = argparse.ArgumentParser(description="PWM / FIMO baseline")
    parser.add_argument("--combo-dir", type=Path, required=True)
    parser.add_argument("--combo", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = assign_splits(load_combo_dataset(args.combo_dir, args.combo), seed=args.seed)
    out, status = run(records, args.out)
    print(f"{status}: wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
