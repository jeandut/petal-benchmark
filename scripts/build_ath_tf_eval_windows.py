#!/usr/bin/env python3
"""Build coordinate-backed Ath TF eval windows from normalized peaks + N0 negatives."""
from __future__ import annotations

import argparse
import csv
import gzip
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.baselines.io import REPO as IO_REPO, WindowRecord, assign_splits
from scripts.eval_harness.schema_writer import build_ath_tf_manifest

HALF = 256
PEAKS = IO_REPO / "data/processed/tf_binding/Ath_peaks_normalized.tsv.gz"
N0_BED = IO_REPO / "data/processed/tf_binding/Ath_N0_negatives.bed.gz"
CHROM_SIZES = IO_REPO / "data/ref/assemblies/Ath/Ath.chrom.sizes"
ASSEMBLY_FA = IO_REPO / "data/ref/assemblies/Ath/Ath.fa"
OUT_BED = IO_REPO / "data/processed/eval/Ath_TF_AT1G19210_windows.bed"


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def read_peaks(gene_id: str) -> List[dict]:
    rows: List[dict] = []
    with gzip.open(PEAKS, "rt") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("gene", "") != gene_id:
                continue
            rows.append(row)
    return rows


def read_n0_windows() -> List[Tuple[str, int, int, str]]:
    windows: List[Tuple[str, int, int, str]] = []
    with gzip.open(N0_BED, "rt") as fh:
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            chrom, start, end, name = parts[0], int(parts[1]), int(parts[2]), parts[3]
            windows.append((chrom, start, end, name))
    return windows


def center_window(chrom: str, summit: int, chrom_sizes: Dict[str, int]) -> Tuple[int, int] | None:
    chrom_len = chrom_sizes.get(chrom)
    if chrom_len is None:
        return None
    start = max(0, summit - HALF)
    end = min(chrom_len, summit + HALF)
    if end - start < 50:
        return None
    return start, end


def write_bed(path: Path, rows: List[Tuple[str, int, int, str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for chrom, start, end, wid, label in rows:
            fh.write(f"{chrom}\t{start}\t{end}\t{wid}\t{label}\n")


def fetch_sequences(
    bed_path: Path,
    fa_path: Path,
    bedtools: str,
) -> Dict[str, str]:
    with tempfile.TemporaryDirectory(prefix="ath_tf_windows_") as tmp:
        out_fa = Path(tmp) / "windows.fa"
        subprocess.run(
            [bedtools, "getfasta", "-fi", str(fa_path), "-bed", str(bed_path), "-fo", str(out_fa), "-name"],
            check=True,
            capture_output=True,
            text=True,
        )
        seqs: Dict[str, str] = {}
        name: str | None = None
        parts: List[str] = []
        with out_fa.open() as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(">"):
                    if name:
                        seqs[name] = "".join(parts).upper()
                    raw_name = line[1:].split()[0]
                    name = raw_name.split("::")[0]
                    parts = []
                else:
                    parts.append(line)
            if name:
                seqs[name] = "".join(parts).upper()
        return seqs


def build_records(
    gene_id: str,
    seed: int,
    chrom_sizes: Dict[str, int],
    bedtools: str,
) -> List[WindowRecord]:
    peaks = read_peaks(gene_id)
    if not peaks:
        raise SystemExit(f"No peaks for gene {gene_id}")

    bed_rows: List[Tuple[str, int, int, str, int]] = []
    peak_meta: Dict[str, dict] = {}

    for i, row in enumerate(peaks):
        chrom = row["peak_chr"]
        summit = int(row["abs_peak_summit"])
        win = center_window(chrom, summit, chrom_sizes)
        if win is None:
            continue
        start, end = win
        wid = f"{gene_id}_pos_{i}"
        bed_rows.append((chrom, start, end, wid, 1))
        peak_meta[wid] = row

    n_pos = len(bed_rows)
    n0 = read_n0_windows()
    if len(n0) < n_pos:
        raise SystemExit(f"Need {n_pos} N0 negatives, only {len(n0)} available")

    rng = random.Random(seed)
    sampled = rng.sample(n0, n_pos)
    for i, (chrom, start, end, name) in enumerate(sampled):
        wid = f"{gene_id}_neg_{i}"
        bed_rows.append((chrom, start, end, wid, 0))

    with tempfile.TemporaryDirectory(prefix="ath_tf_bed_") as tmp:
        tmp_bed = Path(tmp) / "windows.bed"
        write_bed(tmp_bed, bed_rows)
        write_bed(OUT_BED, bed_rows)
        seqs = fetch_sequences(tmp_bed, ASSEMBLY_FA, bedtools)

    records: List[WindowRecord] = []
    for chrom, start, end, wid, label in bed_rows:
        meta = peak_meta.get(wid, {})
        extra = {}
        if meta:
            extra = {
                "peak_chr": meta["peak_chr"],
                "peak_start": meta["peak_start"],
                "peak_end": meta["peak_end"],
            }
        records.append(
            WindowRecord(
                window_id=wid,
                label=label,
                chrom=chrom,
                start=start,
                end=end,
                sequence=seqs.get(wid),
                source=OUT_BED.name,
                extra=extra,
            )
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Ath TF eval windows BED + manifest")
    parser.add_argument("--gene", default="AT1G19210")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bedtools", default="bedtools")
    args = parser.parse_args()

    chrom_sizes = load_chrom_sizes(CHROM_SIZES)
    records = build_records(args.gene, args.seed, chrom_sizes, args.bedtools)
    records = assign_splits(records, seed=args.seed)
    manifest = build_ath_tf_manifest(records, og_id=args.gene)
    print(f"Wrote {OUT_BED} ({len(records)} windows)")
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
