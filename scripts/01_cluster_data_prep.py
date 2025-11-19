#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd


def ensure_executable_exists(executable_name: str) -> None:
    """Raise an error if the required executable is not available on PATH."""
    if shutil.which(executable_name) is None:
        raise RuntimeError(f"Required executable not found on PATH: {executable_name}")


def run_command(command: List[str]) -> None:
    """Run a shell command, raising a clear error on failure."""
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )


def parse_fai_to_sizes(fai_path: Path, sizes_out: Path) -> Path:
    """Convert a .fai index file to a two-column chrom sizes file."""
    with fai_path.open("r") as fin, sizes_out.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            fields = line.split("\t")
            chrom, length = fields[0], fields[1]
            fout.write(f"{chrom}\t{length}\n")
    return sizes_out


def compute_genome_sizes_from_fasta(fasta_path: Path, sizes_out: Path) -> Path:
    """Compute chromosome sizes by streaming the FASTA file (no external tools)."""
    total = 0
    current_chrom = None
    with fasta_path.open("r") as fin, sizes_out.open("w") as fout:
        for raw in fin:
            line = raw.rstrip("\n")
            if line.startswith(">"):
                if current_chrom is not None:
                    fout.write(f"{current_chrom}\t{total}\n")
                current_chrom = line[1:].split()[0]
                total = 0
            else:
                total += len(line)
        if current_chrom is not None:
            fout.write(f"{current_chrom}\t{total}\n")
    return sizes_out


def ensure_genome_sizes(genome_fasta: Path, working_dir: Path) -> Path:
    """Return path to a chrom sizes file derived from FASTA (.fai if present, else attempt samtools, else Python)."""
    fai_path = genome_fasta.with_suffix(genome_fasta.suffix + ".fai")
    sizes_out = working_dir / "genome.sizes"

    if fai_path.exists():
        return parse_fai_to_sizes(fai_path, sizes_out)

    samtools_path = shutil.which("samtools")
    if samtools_path is not None:
        run_command([samtools_path, "faidx", str(genome_fasta)])
        if fai_path.exists():
            return parse_fai_to_sizes(fai_path, sizes_out)

    return compute_genome_sizes_from_fasta(genome_fasta, sizes_out)


def bedtools_getfasta(genome_fasta: Path, bed_path: Path, out_fasta: Path) -> None:
    """Extract FASTA sequences for the intervals in BED using bedtools getfasta."""
    bedtools = shutil.which("bedtools") or "bedtools"
    run_command([bedtools, "getfasta", "-fi", str(genome_fasta), "-bed", str(bed_path), "-fo", str(out_fasta), "-s"])


def bedtools_shuffle(
    bed_in: Path,
    chrom_sizes: Path,
    bed_out: Path,
    seed: int | None,
) -> None:
    """Shuffle BED intervals across the genome while excluding original peaks and avoiding overlaps."""
    bedtools = shutil.which("bedtools") or "bedtools"
    cmd = [bedtools, "shuffle", "-i", str(bed_in), "-g", str(chrom_sizes), "-excl", str(bed_in), "-noOverlapping"]
    if seed is not None:
        cmd += ["-seed", str(seed)]
    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"bedtools shuffle failed\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    bed_out.write_text(completed.stdout)


def read_fasta_sequences(fasta_path: Path) -> List[str]:
    """Parse a FASTA file into a list of sequences."""
    sequences: List[str] = []
    current: List[str] = []
    with fasta_path.open("r") as fin:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current))
                    current = []
            else:
                current.append(line)
        if current:
            sequences.append("".join(current))
    return sequences


def filter_sequences_drop_ns(sequences: Iterable[str]) -> List[str]:
    """Return sequences without ambiguous bases."""
    return [seq.upper() for seq in sequences if "N" not in seq.upper()]


def make_balanced_dataframe(positives: List[str], negatives: List[str], seed: int) -> pd.DataFrame:
    """Return a balanced DataFrame with columns sequence,label."""
    random.Random(seed).shuffle(positives)
    random.Random(seed).shuffle(negatives)
    n = min(len(positives), len(negatives))
    pos_sel = positives[:n]
    neg_sel = negatives[:n]
    df_pos = pd.DataFrame({"sequence": pos_sel, "label": 1})
    df_neg = pd.DataFrame({"sequence": neg_sel, "label": 0})
    df = pd.concat([df_pos, df_neg], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def prepare_dataset(narrowpeak: Path, genome: Path, output_csv: Path, seed: int) -> None:
    """Run bedtools workflow to generate balanced positive/negative sequences and write CSV."""
    ensure_executable_exists("bedtools")
    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        chrom_sizes = ensure_genome_sizes(genome, tmpdir)

        pos_fa = tmpdir / "positives.fa"
        bedtools_getfasta(genome, narrowpeak, pos_fa)

        neg_bed = tmpdir / "negatives.bed"
        bedtools_shuffle(narrowpeak, chrom_sizes, neg_bed, seed)

        neg_fa = tmpdir / "negatives.fa"
        bedtools_getfasta(genome, neg_bed, neg_fa)

        pos_sequences = filter_sequences_drop_ns(read_fasta_sequences(pos_fa))
        neg_sequences = filter_sequences_drop_ns(read_fasta_sequences(neg_fa))

        if not pos_sequences or not neg_sequences:
            raise RuntimeError("No sequences after filtering; check inputs and genome compatibility.")

        df = make_balanced_dataframe(pos_sequences, neg_sequences, seed)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare balanced positive/negative sequence dataset from narrowPeak using bedtools."
    )
    parser.add_argument("--narrowPeak", type=Path, required=True, help="Path to input .narrowPeak (BED-like) file.")
    parser.add_argument("--genome", type=Path, required=True, help="Path to reference genome FASTA.")
    parser.add_argument("--output", type=Path, required=True, help="Path to output CSV file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling and balancing.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    prepare_dataset(narrowpeak=args.narrowPeak, genome=args.genome, output_csv=args.output, seed=args.seed)


if __name__ == "__main__":
    main()


