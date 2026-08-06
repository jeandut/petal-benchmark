#!/usr/bin/env python3
"""Ingest Lu GSE128434 ACR BEDs — proximal + genic only.

Writes data/processed/atac/lu/{Code}_ACRs_proximal.tsv.gz
with columns chrom, start, end, label (type).
"""
from __future__ import annotations

import csv
import gzip
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BED_DIR = REPO / "data/raw/GSE128434/BED"
OUT_DIR = REPO / "data/processed/atac/lu"
LOG = REPO / "data/logs/ingest_lu_acrs.md"

# Lu BED filename -> species code
LU_MAP = {
    "Ath": "Arabidopsis_7days_leaf_ACRs.bed.gz",
    "Aof": "Asparagus_10days_leaf_ACRs.bed.gz",
    "Bdi": "Brachypodium_7days_leaf_ACRs.bed.gz",
    "Esa": "Eutrema_10days_leaf_ACRs.bed.gz",
    "Gma": "Soybean_10days_leaf_ACRs.bed.gz",
    "Hvu": "Barley_7days_leaf_ACRs.bed.gz",
    "Osa": "Rice_7days_leaf_ACRs.bed.gz",
    "Ptr": "Populus_leaf_ACRs.bed.gz",
    "Pvu": "Phaseolus_10days_leaf_ACRs.bed.gz",
    "Sbi": "Sorghum_7days_leaf_ACRs.bed.gz",
    "Spo": "duckweed_3days_after_tranferring_ACRs.bed.gz",
    "Svi": "Setaria_7days_leaf_ACRs.bed.gz",
    "Zma": "Maize_7days_leaf_ACRs.bed.gz",
}

PROXIMAL_TYPES = frozenset({"proximal", "genic"})
OUTPUT_COLS = ["chrom", "start", "end", "label"]


def ingest_species(code: str, bed_name: str) -> dict:
    src = BED_DIR / bed_name
    out = OUT_DIR / f"{code}_ACRs_proximal.tsv.gz"
    if not src.is_file():
        return {"code": code, "status": "MISSING", "src": str(src)}

    n_total = 0
    n_proximal = 0
    n_genic = 0
    n_written = 0

    with gzip.open(out, "wt", newline="") as out_fh:
        writer = csv.DictWriter(out_fh, fieldnames=OUTPUT_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        with gzip.open(src, "rt") as in_fh:
            for line in in_fh:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                n_total += 1
                chrom, start, end, _summit, acr_type = parts[0], parts[1], parts[2], parts[3], parts[4]
                if acr_type not in PROXIMAL_TYPES:
                    continue
                if acr_type == "proximal":
                    n_proximal += 1
                else:
                    n_genic += 1
                writer.writerow({"chrom": chrom, "start": start, "end": end, "label": acr_type})
                n_written += 1

    proximal_frac = n_written / n_total if n_total else 0.0
    return {
        "code": code,
        "status": "OK",
        "n_total": n_total,
        "n_proximal": n_proximal,
        "n_genic": n_genic,
        "n_written": n_written,
        "proximal_fraction": proximal_frac,
        "out": str(out),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [ingest_species(code, bed) for code, bed in sorted(LU_MAP.items())]

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Lu ACR ingest (proximal + genic)\n\nGenerated: {ts}\n",
        f"**Source dir:** `{BED_DIR}`\n",
        f"**Output dir:** `{OUT_DIR}`\n",
        "**Policy:** proximal-only (genic + proximal); distal deferred per SPEC.\n\n",
        "| code | status | total_peaks | proximal | genic | kept | proximal_fraction | output |\n",
        "|------|--------|------------:|---------:|------:|-----:|------------------:|--------|\n",
    ]
    for r in results:
        if r["status"] != "OK":
            lines.append(f"| {r['code']} | {r['status']} | — | — | — | — | — | `{r.get('src','')}` |\n")
            continue
        lines.append(
            f"| {r['code']} | OK | {r['n_total']:,} | {r['n_proximal']:,} | {r['n_genic']:,} | "
            f"{r['n_written']:,} | {r['proximal_fraction']:.1%} | `{r['out']}` |\n"
        )
        print(
            f"{r['code']}: total={r['n_total']:,} kept={r['n_written']:,} "
            f"proximal_frac={r['proximal_fraction']:.1%}"
        )

    LOG.write_text("".join(lines))
    print(f"Wrote {LOG}")


if __name__ == "__main__":
    main()
