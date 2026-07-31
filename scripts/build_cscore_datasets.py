#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
TSV_4 = "~/raw_data/GSE299028_SupplementalDataFile1_4_brassicaceae_filtered_annotated_peaks_with_cscores.tsv"
TSV_10 = "~/raw_data/GSE299028_SupplementalDataFile2_10_plants_filtered_annotated_peaks_with_cscores.tsv"

SPECIES = {
    "Cru": ("Capsella_rubella_Monte_Gargano", TSV_4),
    "Ath": ("Arabidopsis_thaliana_Col-0", TSV_4),
    "Aly": ("Arabidopsis_lyrata_MN47", TSV_4),
    "Bol": ("Brassica_oleracea_TO1000DH3", TSV_4),
    "Osa": ("Oryza_sativa_Nipponbare", TSV_10),
    "Ptr": ("Populus_trichocarpa_Nisqually-1", TSV_10),
    "Sly": ("Solanum_lycopersicum_Heinz-1706-BG", TSV_10),
    "Stu": ("Solanum_tuberosum_DM_1-3-516-R44", TSV_10),
    "Sbi": ("Sorghum_bicolor_RTx430", TSV_10),
}

CSCORE_BINS = {
    "c1": [1],
    "c2c3": [2, 3],
    "c4": [4],
}


class Logger:
    def __init__(self, logfile: Path):
        logfile.parent.mkdir(parents=True, exist_ok=True)
        self.logfile = logfile

    def log(self, message: str) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
        print(line, flush=True)
        with self.logfile.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def expand_path(path: str | Path) -> Path:
    return Path(os.path.expanduser(str(path))).resolve()


def fail(logger: Logger, message: str, code: int = 1) -> None:
    logger.log("ERROR: " + message)
    raise SystemExit(code)


def run_command(command: List[str], logger: Logger, env: Optional[Dict[str, str]] = None) -> None:
    logger.log("Running: " + " ".join(command))
    result = subprocess.run(command, text=True, capture_output=True, env=env)
    if result.stdout:
        for line in result.stdout.rstrip().splitlines():
            logger.log(line)
    if result.stderr:
        for line in result.stderr.rstrip().splitlines():
            logger.log(line)
    if result.returncode != 0:
        fail(logger, f"Command failed with exit code {result.returncode}: {' '.join(command)}")


def check_bpnet_scripts(gc_script_dir: Path, logger: Logger) -> None:
    required = ["get_genomewide_gc_bins.py", "get_gc_background.py"]
    for name in required:
        path = gc_script_dir / name
        if not path.exists():
            fail(logger, f"Missing BPNet script: {path}")


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    chrom_sizes: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                chrom_sizes[fields[0]] = int(fields[1])
    return chrom_sizes


def load_peaks(tsv: Path, tf: str, species_name: str, logger: Logger) -> pd.DataFrame:
    usecols = [
        "peak_chr",
        "peak_start",
        "peak_end",
        "peak_name",
        "peak_foldch",
        "peak_summit",
        "species",
        "tf",
        "c_score",
    ]
    logger.log(f"Loading TSV: {tsv}")
    chunks: List[pd.DataFrame] = []
    for chunk in pd.read_csv(tsv, sep="\t", usecols=usecols, chunksize=250_000):
        sub = chunk[(chunk["tf"].astype(str) == tf) & (chunk["species"].astype(str) == species_name)].copy()
        if not sub.empty:
            chunks.append(sub)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    peaks = pd.concat(chunks, ignore_index=True)
    numeric_cols = ["peak_start", "peak_end", "peak_foldch", "peak_summit", "c_score"]
    for col in numeric_cols:
        peaks[col] = pd.to_numeric(peaks[col], errors="coerce")
    peaks = peaks.dropna(subset=["peak_chr", "peak_start", "peak_end", "peak_foldch", "peak_summit", "c_score"])
    peaks["peak_chr"] = peaks["peak_chr"].astype(str)
    peaks["peak_name"] = peaks["peak_name"].astype(str)
    peaks["peak_start"] = peaks["peak_start"].astype(int)
    peaks["peak_end"] = peaks["peak_end"].astype(int)
    peaks["peak_summit"] = peaks["peak_summit"].astype(int)
    peaks["c_score"] = peaks["c_score"].astype(int)
    return peaks


def build_raw_positive_bed(peaks: pd.DataFrame) -> pd.DataFrame:
    out = peaks.copy()
    out["summit"] = out["peak_start"] + out["peak_summit"]
    out["window_start"] = out["summit"] - 256
    out["window_end"] = out["summit"] + 256
    return pd.DataFrame(
        {
            0: out["peak_chr"],
            1: out["window_start"].astype(int),
            2: out["window_end"].astype(int),
            3: out["peak_name"],
            4: out["peak_foldch"],
            5: ".",
            6: out["summit"].astype(int),
            7: out["peak_start"].astype(int),
            8: out["peak_end"].astype(int),
            9: 256,
        }
    )


def filter_and_dedupe_bed(raw_bed: pd.DataFrame, chrom_sizes: Dict[str, int]) -> pd.DataFrame:
    if raw_bed.empty:
        return raw_bed
    bed = raw_bed[raw_bed[0].isin(chrom_sizes)].copy()
    bed["chrom_size"] = bed[0].map(chrom_sizes)
    bed = bed[(bed[1] >= 1000) & (bed[2] <= (bed["chrom_size"] - 1000))].copy()
    bed = bed.sort_values([0, 6, 4], ascending=[True, True, False])

    kept_rows: List[pd.Series] = []
    for _chrom, chrom_df in bed.groupby(0, sort=False):
        cluster: List[pd.Series] = []
        cluster_start: Optional[int] = None
        for _idx, row in chrom_df.iterrows():
            summit = int(row[6])
            if cluster_start is None or summit - cluster_start <= 10:
                cluster.append(row)
                if cluster_start is None:
                    cluster_start = summit
            else:
                kept_rows.append(max(cluster, key=lambda item: float(item[4])))
                cluster = [row]
                cluster_start = summit
        if cluster:
            kept_rows.append(max(cluster, key=lambda item: float(item[4])))

    if not kept_rows:
        return raw_bed.iloc[0:0].copy()
    clean = pd.DataFrame(kept_rows).drop(columns=["chrom_size"])
    clean = clean.sort_values([0, 1, 2]).reset_index(drop=True)
    return clean


def write_bed(bed: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bed.to_csv(path, sep="\t", header=False, index=False, quoting=csv.QUOTE_NONE)


def ensure_gc_reference(
    species: str,
    genome: Path,
    chrom_sizes: Path,
    gc_script_dir: Path,
    output_dir: Path,
    bedtools: Path,
    logger: Logger,
) -> Path:
    gc_dir = output_dir / "gc_reference"
    gc_dir.mkdir(parents=True, exist_ok=True)
    prefix = gc_dir / f"{species}_gc_bins_512bp"
    gc_bed = gc_dir / f"{species}_gc_bins_512bp.bed"
    if gc_bed.exists():
        logger.log(f"Reusing GC reference: {gc_bed}")
        return gc_bed

    env = os.environ.copy()
    env["PATH"] = str(bedtools.parent) + os.pathsep + env.get("PATH", "")
    env["MPLCONFIGDIR"] = str(output_dir / ".mplconfig")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    run_command(
        [
            sys.executable,
            str(gc_script_dir / "get_genomewide_gc_bins.py"),
            "--ref_fasta",
            str(genome),
            "--chrom_sizes",
            str(chrom_sizes),
            "--output_prefix",
            str(prefix),
            "--inputlen",
            "512",
            "--stride",
            "50",
        ],
        logger,
        env=env,
    )
    if not gc_bed.exists():
        fail(logger, f"Expected GC reference was not created: {gc_bed}")
    return gc_bed


def run_gc_background(
    tf: str,
    bin_name: str,
    clean_bed: Path,
    genome: Path,
    gc_ref: Path,
    gc_script_dir: Path,
    output_dir: Path,
    bedtools: Path,
    logger: Logger,
) -> Path:
    out_dir = output_dir / "gc_negatives" / f"{tf}_{bin_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{tf}_{bin_name}_negatives"
    env = os.environ.copy()
    env["PATH"] = str(bedtools.parent) + os.pathsep + env.get("PATH", "")
    env["MPLCONFIGDIR"] = str(output_dir / ".mplconfig")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    run_command(
        [
            sys.executable,
            str(gc_script_dir / "get_gc_background.py"),
            "--out_dir",
            str(out_dir),
            "--peaks_bed",
            str(clean_bed),
            "--ref_fasta",
            str(genome),
            "--ref_gc_bed",
            str(gc_ref),
            "--flank_size",
            "256",
            "--neg_to_pos_ratio_train",
            "1",
            "--foreground_gc_bed",
            "peaks_gc.bed",
            "--candidate_negatives",
            "candidate_negatives.bed",
            "--output_prefix",
            prefix,
        ],
        logger,
        env=env,
    )
    neg_bed = out_dir / f"{prefix}.bed"
    if not neg_bed.exists():
        fail(logger, f"Expected GC-matched negative BED was not created: {neg_bed}")
    return neg_bed


def getfasta(bedtools: Path, genome: Path, bed: Path, fasta: Path, logger: Logger) -> None:
    run_command([str(bedtools), "getfasta", "-fi", str(genome), "-bed", str(bed), "-fo", str(fasta)], logger)


def read_strict_fasta(path: Path) -> List[str]:
    sequences: List[str] = []
    parts: List[str] = []

    def flush() -> None:
        if not parts:
            return
        seq = "".join(parts).upper()
        if len(seq) == 512 and "N" not in seq:
            sequences.append(seq)

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                flush()
                parts = []
            else:
                parts.append(line)
        flush()
    return sequences


def process_bin(
    args: argparse.Namespace,
    bin_name: str,
    bin_peaks: pd.DataFrame,
    species_name: str,
    tsv: Path,
    genome: Path,
    chrom_sizes_path: Path,
    chrom_sizes: Dict[str, int],
    gc_ref: Path,
    logger: Logger,
) -> Dict[str, object]:
    output_dir = expand_path(args.output_dir)
    prefix = f"{args.species}_{args.tf}_{bin_name}"
    raw_bed_path = output_dir / f"{prefix}_raw.bed"
    clean_bed_path = output_dir / f"{prefix}_positives.bed"
    pos_fasta = output_dir / f"{prefix}_pos.fa"
    neg_fasta = output_dir / f"{prefix}_neg.fa"
    csv_path = output_dir / f"{prefix}_dataset.csv"
    json_path = output_dir / f"{prefix}_dataset.json"

    raw_bed = build_raw_positive_bed(bin_peaks)
    write_bed(raw_bed, raw_bed_path)
    clean_bed = filter_and_dedupe_bed(raw_bed, chrom_sizes)
    write_bed(clean_bed, clean_bed_path)

    row: Dict[str, object] = {
        "bin": bin_name,
        "n_pos_raw": int(len(raw_bed)),
        "n_pos_filtered": int(len(clean_bed)),
        "status": "pending",
    }

    if len(clean_bed) < int(args.min_peaks):
        logger.log(f"WARNING: {bin_name} has {len(clean_bed)} filtered positives, below --min_peaks {args.min_peaks}; skipping bin.")
        row.update({"status": "skipped_low_peaks", "n_pos_clean": 0, "n_neg_raw": 0, "n_neg_clean": 0, "n_final_per_class": 0})
        return row

    neg_bed = run_gc_background(
        tf=args.tf,
        bin_name=bin_name,
        clean_bed=clean_bed_path,
        genome=genome,
        gc_ref=gc_ref,
        gc_script_dir=expand_path(args.gc_script_dir),
        output_dir=output_dir,
        bedtools=expand_path(args.bedtools),
        logger=logger,
    )
    getfasta(expand_path(args.bedtools), genome, clean_bed_path, pos_fasta, logger)
    getfasta(expand_path(args.bedtools), genome, neg_bed, neg_fasta, logger)

    pos = read_strict_fasta(pos_fasta)
    neg = read_strict_fasta(neg_fasta)
    final_n = min(len(pos), len(neg))
    dataset = pd.concat(
        [
            pd.DataFrame({"sequence": pos[:final_n], "label": 1}),
            pd.DataFrame({"sequence": neg[:final_n], "label": 0}),
        ],
        ignore_index=True,
    )
    dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)
    dataset.to_csv(csv_path, index=False)

    metadata = {
        "tf": args.tf,
        "species": args.species,
        "species_name": species_name,
        "bin": bin_name,
        "tsv_used": str(tsv),
        "n_pos_raw": int(len(raw_bed)),
        "n_pos_filtered": int(len(clean_bed)),
        "n_pos_clean": int(len(pos)),
        "n_neg_raw": int(sum(1 for _ in neg_bed.open("r", encoding="utf-8"))),
        "n_neg_clean": int(len(neg)),
        "n_final_per_class": int(final_n),
        "genome_used": str(genome),
        "date_generated": datetime.now().isoformat(timespec="seconds"),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)

    row.update(metadata)
    row["status"] = "done"
    logger.log(f"Saved dataset: {csv_path}")
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build c-score stratified PETAL datasets with BPNet GC-matched negatives.")
    parser.add_argument("--tf", required=True, help="AT gene ID, e.g. AT1G18330")
    parser.add_argument("--species", required=True, choices=sorted(SPECIES), help="Genome code, e.g. Cru, Ath, Osa")
    parser.add_argument("--genome_dir", default="~/petal-benchmark/my_genomes", help="Directory containing <species>.fa")
    parser.add_argument("--chrom_sizes_dir", default="~/petal-benchmark/chrom_sizes", help="Directory containing <species>.chrom.sizes")
    parser.add_argument("--bedtools", default="~/petal-benchmark/bedtools", help="Vendored bedtools binary")
    parser.add_argument(
        "--gc_script_dir",
        default=str(REPO_ROOT / "raw_data" / "cscore_pipeline" / "bpnet_kundajelab_vendored"),
        help="Directory containing vendored BPNet GC scripts",
    )
    parser.add_argument("--output_dir", required=True, help="Directory for output CSVs and metadata")
    parser.add_argument("--min_peaks", type=int, default=100, help="Minimum filtered positives per bin")
    parser.add_argument("--logfile", default="~/petal-benchmark/logs/build_cscore_datasets.log", help="Log file path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = Logger(expand_path(args.logfile))
    output_dir = expand_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    species_name, tsv_template = SPECIES[args.species]
    tsv = expand_path(tsv_template)
    genome = expand_path(args.genome_dir) / f"{args.species}.fa"
    chrom_sizes_path = expand_path(args.chrom_sizes_dir) / f"{args.species}.chrom.sizes"
    bedtools = expand_path(args.bedtools)
    gc_script_dir = expand_path(args.gc_script_dir)

    if not tsv.exists():
        fail(logger, f"Missing TSV, expected: {tsv}")
    if not genome.exists():
        fail(logger, f"Missing genome FASTA, expected: {genome}")
    if not chrom_sizes_path.exists():
        fail(logger, f"Missing chrom.sizes, expected: {chrom_sizes_path}")
    if not bedtools.exists():
        fail(logger, f"Missing bedtools binary, expected: {bedtools}")
    if not gc_script_dir.exists():
        fail(logger, f"Missing BPNet script directory, expected: {gc_script_dir}")
    check_bpnet_scripts(gc_script_dir, logger)

    logger.log(f"Building datasets for tf={args.tf} species={args.species} species_name={species_name}")
    peaks = load_peaks(tsv, args.tf, species_name, logger)
    if peaks.empty:
        fail(logger, f"No rows found for tf={args.tf} species={species_name} in {tsv}")

    dist = peaks["c_score"].value_counts().sort_index()
    logger.log("c_score distribution:")
    for c_score, count in dist.items():
        logger.log(f"  c_score={int(c_score)} count={int(count)}")

    chrom_sizes = load_chrom_sizes(chrom_sizes_path)
    gc_ref = ensure_gc_reference(args.species, genome, chrom_sizes_path, gc_script_dir, output_dir, bedtools, logger)

    rows: List[Dict[str, object]] = []
    for bin_name, values in CSCORE_BINS.items():
        logger.log(f"Processing bin {bin_name}")
        bin_peaks = peaks[peaks["c_score"].isin(values)].copy()
        rows.append(process_bin(args, bin_name, bin_peaks, species_name, tsv, genome, chrom_sizes_path, chrom_sizes, gc_ref, logger))

    summary = pd.DataFrame(rows)
    logger.log("Summary table:")
    logger.log(summary[["bin", "status", "n_pos_raw", "n_pos_filtered", "n_pos_clean", "n_neg_clean", "n_final_per_class"]].to_string(index=False))


if __name__ == "__main__":
    main()
