#!/usr/bin/env python3
"""Add below_min_panel flag to conservation axis outputs and write panel_size report."""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
AXES = {
    "gbm": {
        "path": REPO / "data/processed/methylation/gbm_conservation_rbh_ath.tsv.gz",
        "frac_col": "gbm_frac",
        "label": "§5.4 gbM",
    },
    "acr": {
        "path": REPO / "data/processed/atac/acr_conservation_rbh_ath.tsv.gz",
        "frac_col": "acr_frac",
        "label": "§4.3 ACR",
    },
}
REPORT = REPO / "data/logs/panel_size_report.md"


def spearman_rho(xs: List[float], ys: List[float]) -> float:
    """Spearman rank correlation without scipy."""
    n = len(xs)
    if n < 2:
        return float("nan")

    def ranks(vals: List[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_rank = (i + j + 2) / 2.0  # 1-based average rank
            for k in range(i, j + 1):
                r[order[k]] = avg_rank
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den_x = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    den_y = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if den_x == 0 or den_y == 0:
        return float("nan")
    return num / (den_x * den_y)


def binned_frac_means(panel_sizes: List[int], fracs: List[float]) -> List[Tuple[int, float, int]]:
    """panel_size -> (size, mean_frac, count)."""
    buckets: Dict[int, List[float]] = {}
    for ps, frac in zip(panel_sizes, fracs):
        buckets.setdefault(ps, []).append(frac)
    return [(ps, sum(v) / len(v), len(v)) for ps, v in sorted(buckets.items())]


def flag_axis(path: Path, threshold: int, frac_col: str) -> Tuple[List[dict], dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.is_file():
        shutil.copy2(path, bak)

    rows: List[dict] = []
    panel_sizes: List[int] = []
    fracs: List[float] = []
    size_dist: Counter = Counter()

    with gzip.open(path, "rt", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        if "below_min_panel" not in fieldnames:
            fieldnames.append("below_min_panel")
        for row in reader:
            ps = int(row["panel_size"])
            frac = float(row[frac_col])
            row["below_min_panel"] = "1" if ps < threshold else "0"
            rows.append(row)
            panel_sizes.append(ps)
            fracs.append(frac)
            size_dist[ps] += 1

    with gzip.open(path, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    n_total = len(rows)
    retention = {t: sum(1 for ps in panel_sizes if ps >= t) for t in (3, 5, 8)}
    rho = spearman_rho([float(ps) for ps in panel_sizes], fracs)

    return rows, {
        "n_rows": n_total,
        "size_dist": size_dist,
        "retention": retention,
        "spearman_rho": rho,
        "binned_means": binned_frac_means(panel_sizes, fracs),
        "mean_panel_size": round(sum(panel_sizes) / n_total, 4) if n_total else 0.0,
        "n_below_threshold": sum(1 for ps in panel_sizes if ps < threshold),
    }


def write_report(results: Dict[str, dict], threshold: int) -> None:
    lines = [
        "# Panel size report",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Proposed primary-analysis threshold",
        "",
        f"**Default `min_panel_size` = {threshold}**",
        "",
        "Rationale:",
        "- **3** retains ~all rows but includes many 2-species panels (Ath + 1 ortholog) with high conservation-variance.",
        f"- **{threshold}** requires ≥{threshold} species with resolvable class/ACR — balances power vs. noise; typical methyl panel now spans 5–8 species post-crosswalk.",
        "- **8** is conservative (near-full Lu/methyl panel) and would discard a large fraction of Ath genes lacking broad orthology.",
        "",
        "Rows with `panel_size < threshold` are **flagged** (`below_min_panel=1`), not dropped.",
        "",
    ]

    for key, meta in AXES.items():
        r = results.get(key, {})
        label = meta["label"]
        lines += [
            f"## {label}",
            "",
            f"- rows: **{r.get('n_rows', 0):,}**",
            f"- mean panel_size: **{r.get('mean_panel_size', 0)}**",
            f"- below threshold ({threshold}): **{r.get('n_below_threshold', 0):,}**",
            "",
            "### panel_size distribution",
            "",
            "| panel_size | count |",
            "|------------|------:|",
        ]
        for ps, cnt in sorted(r.get("size_dist", {}).items()):
            lines.append(f"| {ps} | {cnt:,} |")
        lines += [
            "",
            "### rows retained at thresholds",
            "",
            "| min_panel_size | rows retained | fraction |",
            "|----------------|--------------:|---------:|",
        ]
        n = r.get("n_rows", 0) or 1
        for t in (3, 5, 8):
            kept = r.get("retention", {}).get(t, 0)
            lines.append(f"| {t} | {kept:,} | {kept / n:.1%} |")
        rho = r.get("spearman_rho", float("nan"))
        lines += [
            "",
            "### conservation_frac vs panel_size (confound check)",
            "",
            f"- Spearman ρ(panel_size, {meta['frac_col']}): **{rho:.4f}**" if not math.isnan(rho) else "- Spearman: n/a",
            "",
            "| panel_size | mean frac | n |",
            "|------------|----------|--:|",
        ]
        for ps, mean_f, cnt in r.get("binned_means", []):
            lines.append(f"| {ps} | {mean_f:.4f} | {cnt:,} |")
        lines.append("")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Flag below-min panel_size on conservation axes")
    parser.add_argument("--threshold", type=int, default=5, help="min panel_size for primary analysis (default 5)")
    args = parser.parse_args()

    results: Dict[str, dict] = {}
    for key, meta in AXES.items():
        _, stats = flag_axis(meta["path"], args.threshold, meta["frac_col"])
        results[key] = stats
        print(
            f"{key}: n_rows={stats['n_rows']} mean_panel_size={stats['mean_panel_size']} "
            f"retained@5={stats['retention'][5]} rho={stats['spearman_rho']:.4f}"
        )

    write_report(results, args.threshold)
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
