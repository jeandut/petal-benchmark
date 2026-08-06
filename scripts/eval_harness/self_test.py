#!/usr/bin/env python3
"""Harness self-test: chance-level controls on random or shuffled labels."""
from __future__ import annotations

import argparse
import csv
import gzip
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.eval_harness.metrics import auprc_score, mcc_score

LOG = REPO / "data/logs/harness_self_test.md"
MCC_TOLERANCE = 0.15
AUPRC_TOLERANCE = 0.15


@dataclass
class ControlResult:
    name: str
    mcc: float
    auprc: float
    prevalence: float
    n_samples: int
    passed: bool
    note: str


def random_classifier_scores(n: int, rng: random.Random) -> List[float]:
    return [rng.random() for _ in range(n)]


def control_random_windows_random_labels(
    n: int, prevalence: float, seed: int
) -> ControlResult:
    rng = random.Random(seed)
    labels = [1 if rng.random() < prevalence else 0 for _ in range(n)]
    preds = [1 if rng.random() < 0.5 else 0 for _ in range(n)]
    scores = random_classifier_scores(n, rng)
    mcc = mcc_score(labels, preds)
    auprc = auprc_score(labels, scores)
    passed = abs(mcc) <= MCC_TOLERANCE and abs(auprc - prevalence) <= AUPRC_TOLERANCE
    return ControlResult(
        name="random_windows_random_labels",
        mcc=round(mcc, 4),
        auprc=round(auprc, 4),
        prevalence=prevalence,
        n_samples=n,
        passed=passed,
        note="Expect MCC≈0, AUPRC≈prevalence",
    )


def control_real_windows_shuffled_labels(
    labels: Sequence[int], seed: int
) -> ControlResult:
    rng = random.Random(seed)
    labels = list(labels)
    rng.shuffle(labels)
    n = len(labels)
    scores = random_classifier_scores(n, rng)
    preds = [1 if s > 0.5 else 0 for s in scores]
    mcc = mcc_score(labels, preds)
    prevalence = sum(labels) / max(1, n)
    auprc = auprc_score(labels, scores)
    passed = abs(mcc) <= MCC_TOLERANCE and abs(auprc - prevalence) <= AUPRC_TOLERANCE
    return ControlResult(
        name="real_windows_shuffled_labels",
        mcc=round(mcc, 4),
        auprc=round(auprc, 4),
        prevalence=round(prevalence, 4),
        n_samples=n,
        passed=passed,
        note="Real windows; labels permuted — expect chance metrics",
    )


def load_manifest_labels(manifest: Path) -> List[int]:
    opener = gzip.open if str(manifest).endswith(".gz") else open
    labels: List[int] = []
    with opener(manifest, "rt") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            labels.append(int(row["label"]))
    return labels


def run_synthetic(seed: int = 42, n: int = 2000) -> List[ControlResult]:
    prevalence = 0.25
    return [
        control_random_windows_random_labels(n, prevalence, seed),
        control_real_windows_shuffled_labels(
            [1 if random.Random(seed + 99).random() < prevalence else 0 for _ in range(n)],
            seed + 1,
        ),
    ]


def run_on_manifest(manifest: Path, seed: int = 42) -> List[ControlResult]:
    labels = load_manifest_labels(manifest)
    prevalence = sum(labels) / max(1, len(labels))
    return [
        control_random_windows_random_labels(len(labels), prevalence, seed),
        control_real_windows_shuffled_labels(labels, seed + 1),
    ]


def write_log(results: List[ControlResult], mode: str, gate_pass: bool, manifest: Optional[Path]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Harness self-test",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"**Mode:** `{mode}`",
        f"**Manifest:** `{manifest}`" if manifest else "",
        "",
        f"**Gate:** {'PASS' if gate_pass else 'FAIL'} (|MCC| ≤ {MCC_TOLERANCE}, |AUPRC−prev| ≤ {AUPRC_TOLERANCE})",
        "",
        "| control | MCC | AUPRC | prevalence | n | PASS |",
        "|---------|-----|-------|------------|---|------|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.mcc} | {r.auprc} | {r.prevalence} | {r.n_samples} | "
            f"{'yes' if r.passed else 'NO'} |"
        )
    LOG.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval harness self-test")
    parser.add_argument("--manifest", type=Path, help="§6.2 eval manifest (real Ath smoke)")
    parser.add_argument("--synthetic", action="store_true", help="Run without manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=2000)
    args = parser.parse_args()

    if args.manifest and args.manifest.is_file():
        results = run_on_manifest(args.manifest, seed=args.seed)
        mode = "real"
    else:
        results = run_synthetic(args.seed, args.n)
        mode = "synthetic"

    gate_pass = all(r.passed for r in results)
    write_log(results, mode, gate_pass, args.manifest if args.manifest else None)

    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"{r.name}: {status} MCC={r.mcc} AUPRC={r.auprc} (prev={r.prevalence})")
    print(f"Gate: {'PASS' if gate_pass else 'FAIL'}")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
