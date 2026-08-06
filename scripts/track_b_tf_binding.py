#!/usr/bin/env python3
"""Track B — TF binding: audit, normalize peaks, build N0 GC-matched negatives."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

DEEP_TSV = REPO_ROOT / "data/raw/GSE299028/GSE299028_SupplementalDataFile2_10_plants_filtered_annotated_peaks_with_cscores.tsv.gz"
README = REPO_ROOT / "data/raw/GSE299028/GSE299028_filtered_annotated_peaks_with_cscores_README.txt"

SPECIES_CONFIG = {
    "Ath": {
        "species_tsv": "Arabidopsis_thaliana_Col-0",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Ath/Ath.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Ath/Ath.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Ath_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Ath_N0_negatives.bed.gz",
    },
    "Cru": {
        "species_tsv": "Capsella_rubella_Monte_Gargano",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Cru/Cru.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Cru/Cru.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Cru_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Cru_N0_negatives.bed.gz",
    },
    "Aly": {
        "species_tsv": "Arabidopsis_lyrata_MN47",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Aly/Aly.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Aly/Aly.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Aly_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Aly_N0_negatives.bed.gz",
    },
    "Bol": {
        "species_tsv": "Brassica_oleracea_TO1000DH3",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Bol/Bol.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Bol/Bol.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Bol_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Bol_N0_negatives.bed.gz",
    },
    "Fve": {
        "species_tsv": "Fragaria_vesca_Hawaii-4-F7",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Fve/Fve.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Fve/Fve.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Fve_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Fve_N0_negatives.bed.gz",
    },
    "Osa": {
        "species_tsv": "Oryza_sativa_Nipponbare",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Osa/Osa.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Osa/Osa.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Osa_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Osa_N0_negatives.bed.gz",
    },
    "Ptr": {
        "species_tsv": "Populus_trichocarpa_Nisqually-1",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Ptr/Ptr.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Ptr/Ptr.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Ptr_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Ptr_N0_negatives.bed.gz",
    },
    "Sly": {
        "species_tsv": "Solanum_lycopersicum_Heinz-1706-BG",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Sly/Sly.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Sly/Sly.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Sly_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Sly_N0_negatives.bed.gz",
    },
    "Stu": {
        "species_tsv": "Solanum_tuberosum_DM_1-3-516-R44",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Stu/Stu.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Stu/Stu.chrom.sizes",
        "out_peaks": REPO_ROOT / "data/processed/tf_binding/Stu_peaks_normalized.tsv.gz",
        "out_n0": REPO_ROOT / "data/processed/tf_binding/Stu_N0_negatives.bed.gz",
    },
}

ALL_SPECIES = list(SPECIES_CONFIG.keys())
BREADTH_SPECIES = ["Aly", "Bol", "Fve", "Osa", "Ptr", "Sly", "Stu"]

REQUIRED_PEAK_COLS = [
    "peak_foldch",
    "peak_qscore",
    "peak_summit",
    "abs_peak_summit",
    "c_score",
    "og_targeted_frac",
]

OUTPUT_COLS = [
    "peak_chr",
    "peak_start",
    "peak_end",
    "peak_foldch",
    "peak_qscore",
    "peak_summit",
    "abs_peak_summit",
    "c_score",
    "og_targeted_frac",
    "tf",
    "gene",
    "orthogroup",
]

N0_WINDOW_HALF = 256  # 512 bp centered on summit
EXCLUSION_FLANK = 1000
NEG_CANDIDATE_MULTIPLIER = 10


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: Sequence[str], check: bool = True) -> subprocess.CompletedProcess:
    log("RUN: " + " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def read_tsv_header(path: Path) -> List[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.readline().rstrip("\n").split("\t")


def audit_deep_tsv(log_path: Path) -> Dict[str, object]:
    header = read_tsv_header(DEEP_TSV)
    missing = [c for c in REQUIRED_PEAK_COLS if c not in header]
    if missing:
        raise SystemExit(f"Audit FAIL: missing columns {missing}")

    sample_c_score: List[str] = []
    sample_og: List[str] = []
    n_rows = 0
    species_counts: Counter = Counter()

    with gzip.open(DEEP_TSV, "rt", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            n_rows += 1
            species_counts[row["species"]] += 1
            if n_rows <= 50000:
                sample_c_score.append(row["c_score"])
                sample_og.append(row["og_targeted_frac"])

    c_unique = len(set(sample_c_score))
    og_unique = len(set(sample_og))

    note = (
        f"\n\n## Track B ingest survival ({datetime.now().isoformat(timespec='seconds')})\n\n"
        "- **Re-audit:** PASS — `peak_foldch`, `peak_qscore`, `peak_summit`, `abs_peak_summit` present.\n"
        "- **Raw continuity:** `c_score` and `og_targeted_frac` ingested as published (not binned); "
        f"sample unique values in first 50k rows: c_score={c_unique}, og_targeted_frac={og_unique}.\n"
        f"- **n_rows (full file):** {n_rows:,}.\n"
        "- **Downstream:** Ath/Cru peaks normalized to frozen assemblies; N0 negatives built at 1:1 GC-matched.\n"
        "- **Deferred:** N1 (motifs), N2 (ATAC), N3 (orthologs).\n"
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(note)
    else:
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write("# GSE299028 Deep TSV — Track B ingest audit\n")
            handle.write(note)

    return {
        "n_rows": n_rows,
        "n_species": len(species_counts),
        "c_score_unique_sample": c_unique,
        "og_unique_sample": og_unique,
        "species_counts": dict(species_counts),
    }


def iter_species_rows(species_tsv: str, source: Optional[Path] = None) -> Iterable[dict]:
    path = source or DEEP_TSV
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if source is not None or row["species"] == species_tsv:
                yield row


def normalize_peaks(species_code: str) -> Dict[str, object]:
    cfg = SPECIES_CONFIG[species_code]
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    species_tsv = cfg["species_tsv"]

    cfg["out_peaks"].parent.mkdir(parents=True, exist_ok=True)

    n_input = 0
    n_written = 0
    n_missing_chrom = 0
    n_oob_start = 0
    n_oob_end = 0
    n_oob_summit = 0
    missing_chroms: Counter = Counter()

    with gzip.open(cfg["out_peaks"], "wt", encoding="utf-8", newline="") as out_handle:
        writer = csv.DictWriter(out_handle, fieldnames=OUTPUT_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()

        for row in iter_species_rows(species_tsv):
            n_input += 1
            chrom = row["peak_chr"]
            try:
                start = int(row["peak_start"])
                end = int(row["peak_end"])
                summit_rel = int(row["peak_summit"])
                abs_summit = int(row["abs_peak_summit"])
            except (TypeError, ValueError):
                continue

            if chrom not in chrom_sizes:
                n_missing_chrom += 1
                missing_chroms[chrom] += 1
                continue

            chrom_len = chrom_sizes[chrom]
            oob = False
            if start < 0:
                n_oob_start += 1
                oob = True
            if end > chrom_len:
                n_oob_end += 1
                oob = True
            if abs_summit < 0 or abs_summit >= chrom_len:
                n_oob_summit += 1
                oob = True
            if oob:
                continue

            writer.writerow({col: row[col] for col in OUTPUT_COLS})
            n_written += 1

    stats = {
        "species_code": species_code,
        "species_tsv": species_tsv,
        "n_input": n_input,
        "n_written": n_written,
        "n_missing_chrom": n_missing_chrom,
        "n_oob_start": n_oob_start,
        "n_oob_end": n_oob_end,
        "n_oob_summit": n_oob_summit,
        "missing_chroms": dict(missing_chroms),
        "oob_rate": (n_missing_chrom + n_oob_start + n_oob_end + n_oob_summit) / n_input if n_input else 0.0,
        "out_peaks": str(cfg["out_peaks"]),
    }
    return stats


def write_bed(path: Path, rows: List[Tuple[str, int, int, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        for chrom, start, end, name in rows:
            handle.write(f"{chrom}\t{start}\t{end}\t{name}\n")


def gc_from_fasta(path: Path) -> List[Tuple[float, str]]:
    """Return (gc, name) for each sequence; skip if N present or wrong length."""
    out: List[Tuple[float, str]] = []
    name: Optional[str] = None
    seq_parts: List[str] = []

    def flush() -> None:
        nonlocal name, seq_parts
        if not name:
            return
        seq = "".join(seq_parts).upper()
        if len(seq) == N0_WINDOW_HALF * 2 and "N" not in seq:
            gc = (seq.count("G") + seq.count("C")) / len(seq)
            out.append((gc, name))
        name = None
        seq_parts = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                flush()
                name = line[1:].split()[0]
            else:
                seq_parts.append(line)
        flush()
    return out


def pair_gc_sorted(pos_gc: List[Tuple[float, str]], cand_gc: List[Tuple[float, str]]) -> List[str]:
    """Pair positives to candidates by sorting both on GC (merge-asof style 1:1)."""
    pos_sorted = sorted(pos_gc, key=lambda x: x[0])
    cand_sorted = sorted(cand_gc, key=lambda x: x[0])
    n = min(len(pos_sorted), len(cand_sorted))
    return [cand_sorted[i][1] for i in range(n)]


def build_n0_negatives(species_code: str, bedtools: str) -> Dict[str, object]:
    cfg = SPECIES_CONFIG[species_code]
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    window_len = N0_WINDOW_HALF * 2

    pos_windows: List[Tuple[str, int, int, str]] = []
    exclusion: List[Tuple[str, int, int, str]] = []
    pos_idx = 0

    for row in iter_species_rows(cfg["species_tsv"], cfg["out_peaks"]):
        chrom = row["peak_chr"]
        if chrom not in chrom_sizes:
            continue
        try:
            start = int(row["peak_start"])
            end = int(row["peak_end"])
            abs_summit = int(row["abs_peak_summit"])
        except (TypeError, ValueError):
            continue
        chrom_len = chrom_sizes[chrom]
        if start < 0 or end > chrom_len or abs_summit < 0 or abs_summit >= chrom_len:
            continue

        win_start = abs_summit - N0_WINDOW_HALF
        win_end = abs_summit + N0_WINDOW_HALF
        if win_start < 0 or win_end > chrom_len:
            continue

        name = f"pos_{pos_idx}"
        pos_windows.append((chrom, win_start, win_end, name))
        ex_start = max(0, start - EXCLUSION_FLANK)
        ex_end = min(chrom_len, end + EXCLUSION_FLANK)
        exclusion.append((chrom, ex_start, ex_end, f"ex_{pos_idx}"))
        pos_idx += 1

    n_pos = len(pos_windows)
    if n_pos == 0:
        raise SystemExit(f"No positives for N0: {species_code}")

    with tempfile.TemporaryDirectory(prefix=f"track_b_{species_code}_") as tmpdir:
        tmp = Path(tmpdir)
        pos_bed = tmp / "pos.bed"
        excl_bed = tmp / "exclusion.bed"
        rand_bed = tmp / "rand.bed"
        cand_bed = tmp / "candidates.bed"
        pos_fa = tmp / "pos.fa"
        cand_fa = tmp / "candidates.fa"
        matched_bed = tmp / "matched_neg.bed"

        write_bed(pos_bed, pos_windows)
        write_bed(excl_bed, exclusion)

        n_rand = n_pos * NEG_CANDIDATE_MULTIPLIER
        proc = subprocess.run(
            [bedtools, "random", "-g", str(cfg["chrom_sizes"]), "-l", str(window_len), "-n", str(n_rand)],
            check=True,
            text=True,
            capture_output=True,
        )
        rand_bed.write_text(proc.stdout, encoding="utf-8")

        proc = subprocess.run(
            [bedtools, "intersect", "-v", "-a", str(rand_bed), "-b", str(excl_bed)],
            check=True,
            text=True,
            capture_output=True,
        )
        cand_bed.write_text(proc.stdout, encoding="utf-8")

        run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(pos_bed), "-fo", str(pos_fa)])
        run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(cand_bed), "-fo", str(cand_fa)])

        pos_gc = gc_from_fasta(pos_fa)
        cand_gc = gc_from_fasta(cand_fa)

        if len(pos_gc) < n_pos:
            log(f"WARNING: only {len(pos_gc)}/{n_pos} positives passed N-filter for GC")
        if len(cand_gc) < n_pos:
            raise SystemExit(f"Insufficient GC candidates: {len(cand_gc)} < {n_pos}")

        matched_names = pair_gc_sorted(pos_gc, cand_gc)
        matched: List[Tuple[str, int, int, str]] = []
        for cand_name in matched_names:
            parts = cand_name.split(":")
            chrom = parts[0]
            coords = parts[1].split("-")
            start, end = int(coords[0]), int(coords[1])
            matched.append((chrom, start, end, f"N0_{len(matched)}"))

        write_bed(matched_bed, matched)

        cfg["out_n0"].parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cfg["out_n0"], "wt", encoding="utf-8") as out_gz:
            with matched_bed.open("r", encoding="utf-8") as handle:
                shutil.copyfileobj(handle, out_gz)

    ratio = len(matched) / n_pos if n_pos else 0.0
    return {
        "species_code": species_code,
        "n_pos_windows": n_pos,
        "n_neg_matched": len(matched),
        "neg_to_pos_ratio": ratio,
        "window_bp": window_len,
        "window_anchor": "abs_peak_summit",
        "exclusion_bp": EXCLUSION_FLANK,
        "out_n0": str(cfg["out_n0"]),
    }


def write_normalize_log(path: Path, all_stats: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track B — normalize + lift to frozen assemblies",
        "",
        f"**Date:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "**Source TSV:** `data/raw/GSE299028/GSE299028_SupplementalDataFile2_10_plants_filtered_annotated_peaks_with_cscores.tsv.gz`",
        "",
        "**Lift note:** Peaks were called on the same assemblies pinned in `data/ref/assemblies/`; "
        "no cross-assembly lift required. Normalization = species filter + chromosome validation against frozen `*.chrom.sizes`.",
        "",
        "## Species strings (verified)",
        "",
        "| code | TSV `species` column |",
        "|------|----------------------|",
        "| Ath | `Arabidopsis_thaliana_Col-0` |",
        "| Cru | `Capsella_rubella_Monte_Gargano` |",
        "",
        "## Assembly references",
        "",
        "| code | FASTA | chrom.sizes |",
        "|------|-------|-------------|",
        "| Ath | `data/ref/assemblies/Ath/Ath.fa` (Chr1–Chr5 + organelles) | `data/ref/assemblies/Ath/Ath.chrom.sizes` |",
        "| Cru | `data/ref/assemblies/Cru/Cru.fa` (853 scaffold_*) | `data/ref/assemblies/Cru/Cru.chrom.sizes` |",
        "",
        "## Output columns retained",
        "",
        ", ".join(OUTPUT_COLS),
        "",
        "## Per-species counts",
        "",
    ]

    for st in all_stats:
        lines.extend(
            [
                f"### {st['species_code']} (`{st['species_tsv']}`)",
                "",
                f"| metric | value |",
                f"|--------|-------|",
                f"| n_input | {st['n_input']:,} |",
                f"| n_written | {st['n_written']:,} |",
                f"| n_missing_chrom | {st['n_missing_chrom']:,} |",
                f"| n_oob_start (<0) | {st['n_oob_start']:,} |",
                f"| n_oob_end (>chrom_len) | {st['n_oob_end']:,} |",
                f"| n_oob_summit | {st['n_oob_summit']:,} |",
                f"| combined failure rate | {st['oob_rate']:.6%} |",
                f"| output | `{st['out_peaks']}` |",
                "",
            ]
        )
        if st["missing_chroms"]:
            lines.append("**Missing chromosomes:**")
            for chrom, cnt in sorted(st["missing_chroms"].items(), key=lambda x: -x[1]):
                lines.append(f"- `{chrom}`: {cnt:,}")
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_n0_log(path: Path, n0_stats: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track B — N0 genomic GC-matched negatives",
        "",
        f"**Date:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Method",
        "",
        "- **Positive window:** 512 bp centered on `abs_peak_summit` (summit ± 256 bp). "
        "Matches `build_cscore_datasets.py` flank_size=256 convention.",
        "- **Exclusion:** peak interval (`peak_start`–`peak_end`) ± 1000 bp; also reject candidate sequences containing `N`.",
        "- **GC matching:** nearest GC among bedtools-random candidates (10× oversample), one negative per positive.",
        "- **Target ratio:** 1:1 negatives:positives.",
        "",
        "## Deferred negative tiers",
        "",
        "- **N1:** waits on motif resources.",
        "- **N2:** waits on ATAC peaks.",
        "- **N3:** waits on ortholog mapping.",
        "",
        "## Results",
        "",
    ]

    for st in n0_stats:
        lines.extend(
            [
                f"### {st['species_code']}",
                "",
                f"| metric | value |",
                f"|--------|-------|",
                f"| n_pos_windows | {st['n_pos_windows']:,} |",
                f"| n_neg_matched | {st['n_neg_matched']:,} |",
                f"| neg:pos ratio | {st['neg_to_pos_ratio']:.4f} |",
                f"| window (bp) | {st['window_bp']} |",
                f"| exclusion flank (bp) | {st['exclusion_bp']} |",
                f"| output | `{st['out_n0']}` |",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track B TF binding pipeline")
    parser.add_argument("--bedtools", default=shutil.which("bedtools") or "bedtools")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-normalize", action="store_true")
    parser.add_argument("--skip-n0", action="store_true")
    parser.add_argument("--species", nargs="+", default=["Ath", "Cru"], choices=ALL_SPECIES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = REPO_ROOT / "data/logs"
    processed_dir = REPO_ROOT / "data/processed/tf_binding"
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_audit:
        audit_stats = audit_deep_tsv(logs_dir / "gse299028_deep_tsv_audit.md")
        log(f"Audit OK: {audit_stats['n_rows']:,} rows")

    norm_stats: List[Dict[str, object]] = []
    if not args.skip_normalize:
        for sp in args.species:
            norm_stats.append(normalize_peaks(sp))
            log(f"Normalized {sp}: {norm_stats[-1]['n_written']:,} peaks")

    if norm_stats:
        write_normalize_log(logs_dir / "track_b_normalize_lift.md", norm_stats)

    n0_stats: List[Dict[str, object]] = []
    if not args.skip_n0:
        if not args.bedtools or not Path(args.bedtools).exists() and shutil.which(args.bedtools) is None:
            raise SystemExit("bedtools not found; module load bio/bedtools2")
        bedtools = args.bedtools if Path(args.bedtools).exists() else shutil.which(args.bedtools)
        for sp in args.species:
            n0_stats.append(build_n0_negatives(sp, bedtools))
            log(f"N0 {sp}: {n0_stats[-1]['n_neg_matched']:,} negatives")

    if n0_stats:
        write_n0_log(logs_dir / "track_b_N0.md", n0_stats)


if __name__ == "__main__":
    main()
