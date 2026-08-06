#!/usr/bin/env python3
"""Quick GC audit for ATAC negative tiers."""
import gzip
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FA = REPO / "data/ref/assemblies/Ath/Ath.fa"
POS = REPO / "data/processed/atac/Ath_atac_eval_regions.bed"
NEG_DIR = REPO / "data/processed/atac/negatives"


def gc_from_fa(path: Path):
    gcs = []
    name = None
    parts = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seq = "".join(parts).upper()
                    if seq and "N" not in seq:
                        gcs.append((seq.count("G") + seq.count("C")) / len(seq))
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
    if name:
        seq = "".join(parts).upper()
        if seq and "N" not in seq:
            gcs.append((seq.count("G") + seq.count("C")) / len(seq))
    return gcs


def main():
    bedtools = "bedtools"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        subprocess.run(
            [bedtools, "getfasta", "-fi", str(FA), "-bed", str(POS), "-fo", str(tmp / "pos.fa")],
            check=True,
        )
        pos_gc = gc_from_fa(tmp / "pos.fa")
        pos_mean = statistics.mean(pos_gc)
        print(f"POS: n={len(pos_gc)} mean={pos_mean:.4f} sd={statistics.pstdev(pos_gc):.4f}")
        for tier in ("A0", "A1", "A2", "A3"):
            bed_gz = NEG_DIR / f"Ath_{tier}.bed.gz"
            bed = tmp / f"{tier}.bed"
            with gzip.open(bed_gz, "rt") as src, bed.open("w") as dst:
                dst.write(src.read())
            subprocess.run(
                [bedtools, "getfasta", "-fi", str(FA), "-bed", str(bed), "-fo", str(tmp / f"{tier}.fa")],
                check=True,
            )
            gcs = gc_from_fa(tmp / f"{tier}.fa")
            mean = statistics.mean(gcs)
            print(
                f"{tier}: n={len(gcs)} mean={mean:.4f} sd={statistics.pstdev(gcs):.4f} "
                f"diff={abs(mean - pos_mean):.4f}"
            )


if __name__ == "__main__":
    main()
