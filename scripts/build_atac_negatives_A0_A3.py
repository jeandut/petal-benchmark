#!/usr/bin/env python3
"""Build ATAC-native negative tiers A0–A3 for Ath (optionally Cru).

Tiers are emitted separately (never merged). Target class balance 1:1 pos:neg per tier.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

SPECIES_CFG = {
    "Ath": {
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Ath/Ath.chrom.sizes",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Ath/Ath.fa",
        "gff": REPO_ROOT / "data/ref/assemblies/Ath/Ath.gff3",
        "te_bed": REPO_ROOT / "data/ref/assemblies/Ath/Ath.TE.bed",
        "acr_bed": REPO_ROOT / "data/processed/atac/Ath_GSE128434_ACRs.bed.gz",
        "eval_regions": REPO_ROOT / "data/processed/atac/Ath_atac_eval_regions.bed",
        "out_dir": REPO_ROOT / "data/processed/atac/negatives",
    },
    "Cru": {
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Cru/Cru.chrom.sizes",
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Cru/Cru.fa",
        "gff": REPO_ROOT / "data/ref/assemblies/Cru/Cru.gff3",
        "te_bed": None,
        "acr_bed": REPO_ROOT / "data/processed/atac/Cru_merged_macs3_peaks.bed.gz",
        "eval_regions": REPO_ROOT / "data/processed/atac/Cru_atac_eval_regions.bed",
        "out_dir": REPO_ROOT / "data/processed/atac/negatives",
    },
}

RBH_DIR = REPO_ROOT / "data/ref/orthology/rbh_ath_anchored"
LU_ATAC = REPO_ROOT / "data/processed/atac/lu"
LOG_PATH = REPO_ROOT / "data/logs/atac_negatives_A0_A3.md"

LU_GFF = {
    "Osa": REPO_ROOT / "data/ref/assemblies/Osa/Osa.gff3",
    "Ptr": REPO_ROOT / "data/ref/assemblies/Ptr/Ptr.gff3",
    "Esa": REPO_ROOT / "data/ref/assemblies/Esa/Esa.gff3",
    "Bdi": REPO_ROOT / "data/ref/annotations/Bdi/Bdi.gff3.gz",
}

EXCLUSION_FLANK = 1000
TSS_PROXIMAL_BP = 2000
PEAK_GAP = 75
SHOULDER_OFFSET = 200
SHOULDER_GAP = 75
CANDIDATE_MULTIPLIER = 20
TARGET_RATIO = 1.0
GC_BIN_WIDTH = 0.02
GC_MATCH_THRESHOLD = 0.03
MAX_GENE_DIST_BP = 2000
ALL_TIERS = ("A0", "A1", "A2", "A3")
A3_PARTNERS = ["Cru", "Osa", "Ptr", "Esa", "Bdi"]

GFF_TO_ASM_CHROM = {
    "NC_003070.9": "Chr1",
    "NC_003071.7": "Chr2",
    "NC_003074.8": "Chr3",
    "NC_003075.7": "Chr4",
    "NC_003076.8": "Chr5",
}


@dataclass(frozen=True)
class Window:
    chrom: str
    start: int
    end: int
    name: str

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Gene:
    chrom: str
    start: int
    end: int
    strand: str
    gene_id: str

    @property
    def tss(self) -> int:
        return self.start if self.strand == "+" else self.end

    @property
    def center(self) -> int:
        return (self.start + self.end) // 2


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    log("RUN: " + " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def write_bed(path: Path, rows: Iterable[Tuple[str, int, int, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        for chrom, start, end, name in rows:
            handle.write(f"{chrom}\t{start}\t{end}\t{name}\n")


def write_bed_gz(path: Path, rows: Iterable[Tuple[str, int, int, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        for chrom, start, end, name in rows:
            handle.write(f"{chrom}\t{start}\t{end}\t{name}\n")
            n += 1
    return n


def bed_name(chrom: str, start: int, end: int) -> str:
    return f"{chrom}:{start}-{end}"


def bed_name_to_coords(name: str) -> Tuple[str, int, int]:
    chrom, rest = name.split(":", 1)
    start_s, end_s = rest.split("-", 1)
    return chrom, int(start_s), int(end_s)


def strip_isoform(gene_id: str) -> str:
    prev = None
    g = gene_id.strip()
    while g != prev:
        prev = g
        g = re.sub(r"\.t\d+$", "", g)
        g = re.sub(r"\.p$", "", g)
        g = re.sub(r"\.v\d+\.\d+$", "", g)
        g = re.sub(r"\.a\d+$", "", g)
        g = re.sub(r"\.\d+$", "", g)
    return g


def normalize_ath_gene(gene_id: str) -> str:
    g = gene_id.strip().replace("gene-", "")
    return strip_isoform(g)


def normalize_cru_gene(gene_id: str) -> str:
    g = gene_id.strip()
    g = re.sub(r"\.p$", "", g)
    m = re.match(r"(Carub\.\d+s\d+)", g)
    if m:
        return m.group(1)
    return strip_isoform(g)


def load_eval_regions(path: Path, chrom_sizes: Dict[str, int]) -> List[Window]:
    rows: List[Window] = []
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if not line.strip() or line.startswith("chrom"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom, start_s, end_s = parts[0], parts[1], parts[2]
            if chrom not in chrom_sizes:
                continue
            start, end = int(start_s), int(end_s)
            if start < 0 or end > chrom_sizes[chrom] or start >= end:
                continue
            name = parts[3] if len(parts) > 3 else f"pos_{i}"
            rows.append(Window(chrom, start, end, name))
    return rows


def load_acr_peaks(path: Path, chrom_sizes: Dict[str, int]) -> List[Window]:
    rows: List[Window] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if not line.strip() or line.startswith("chrom"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom, start_s, end_s = parts[0], parts[1], parts[2]
            if chrom not in chrom_sizes:
                continue
            start, end = int(start_s), int(end_s)
            if start < 0 or end > chrom_sizes[chrom] or start >= end:
                continue
            rows.append(Window(chrom, start, end, f"peak_{i}"))
    return rows


def build_exclusion_bed(
    peaks: Sequence[Window],
    chrom_sizes: Dict[str, int],
    flank: int = EXCLUSION_FLANK,
) -> List[Tuple[str, int, int, str]]:
    rows: List[Tuple[str, int, int, str]] = []
    for i, peak in enumerate(peaks):
        chrom_len = chrom_sizes[peak.chrom]
        ex_start = max(0, peak.start - flank)
        ex_end = min(chrom_len, peak.end + flank)
        rows.append((peak.chrom, ex_start, ex_end, f"ex_{i}"))
    return rows


def build_peak_gap_exclusion(
    peaks: Sequence[Window],
    chrom_sizes: Dict[str, int],
    gap: int,
) -> List[Tuple[str, int, int, str]]:
    rows: List[Tuple[str, int, int, str]] = []
    for i, peak in enumerate(peaks):
        chrom_len = chrom_sizes[peak.chrom]
        ex_start = max(0, peak.start - gap)
        ex_end = min(chrom_len, peak.end + gap)
        rows.append((peak.chrom, ex_start, ex_end, f"pg_{i}"))
    return rows


def parse_gff_genes(gff_path: Path, chrom_map: Optional[Dict[str, str]] = None) -> List[Gene]:
    genes: List[Gene] = []
    gz = str(gff_path).endswith(".gz")
    fh = gzip.open(gff_path, "rt", encoding="utf-8") if gz else gff_path.open(encoding="utf-8")
    with fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = parts[0]
            if chrom_map and chrom in chrom_map:
                chrom = chrom_map[chrom]
            start, end = int(parts[3]), int(parts[4])
            strand = parts[6] if parts[6] in ("+", "-") else "+"
            attrs = parts[8]
            gene_id: Optional[str] = None
            for pattern in (r"locus_tag=([^;]+)", r"ID=([^;]+)", r"Name=([^;]+)"):
                m = re.search(pattern, attrs)
                if m:
                    gene_id = m.group(1).replace("gene-", "").replace("gene:", "")
                    break
            if gene_id:
                genes.append(Gene(chrom, start, end, strand, gene_id))
    return genes


def genes_by_chrom(genes: Iterable[Gene]) -> Dict[str, List[Gene]]:
    by_chrom: Dict[str, List[Gene]] = defaultdict(list)
    for gene in genes:
        by_chrom[gene.chrom].append(gene)
    for chrom in by_chrom:
        by_chrom[chrom].sort(key=lambda g: g.center)
    return by_chrom


def nearest_gene(genes: Sequence[Gene], pos: int, max_dist: int) -> Optional[Gene]:
    if not genes:
        return None
    centers = [g.center for g in genes]
    i = bisect_left(centers, pos)
    best: Optional[Gene] = None
    best_dist = max_dist + 1
    for j in (i - 1, i):
        if 0 <= j < len(genes):
            gene = genes[j]
            if gene.start <= pos <= gene.end:
                return gene
            dist = min(abs(pos - gene.start), abs(pos - gene.end), abs(gene.center - pos))
            if dist < best_dist:
                best_dist = dist
                best = gene
    return best if best_dist <= max_dist else None


def distance_to_nearest_gene(
    window: Window,
    genes_by_chr: Dict[str, List[Gene]],
) -> float:
    genes = genes_by_chr.get(window.chrom, [])
    mid = (window.start + window.end) // 2
    gene = nearest_gene(genes, mid, MAX_GENE_DIST_BP * 5)
    if not gene:
        return float(MAX_GENE_DIST_BP * 5)
    if gene.start <= mid <= gene.end:
        return 0.0
    return float(min(abs(mid - gene.start), abs(mid - gene.end)))


def intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def resolve_assembly_fa(cfg: dict) -> Tuple[Path, bool]:
    """Prefer softmasked assembly for GC computation when present."""
    base = Path(cfg["assembly_fa"])
    soft = base.parent / f"{base.name}.softmasked"
    if soft.is_file():
        return soft, True
    return base, False


def sequence_gc(seq: str, softmasked: bool) -> Optional[Tuple[float, int]]:
    if softmasked:
        unmasked = [c for c in seq if c.isupper()]
        seq_u = "".join(unmasked).upper()
    else:
        seq_u = seq.upper()
    if not seq_u or "N" in seq_u:
        return None
    return (seq_u.count("G") + seq_u.count("C")) / len(seq_u), len(seq_u)


def read_fasta_seqs(path: Path, softmasked: bool = False) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    parts: List[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(parts)
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
        if name:
            seqs[name] = "".join(parts)
    return seqs


def gc_from_fasta(path: Path, softmasked: bool = False) -> List[Tuple[float, str, int]]:
    out: List[Tuple[float, str, int]] = []
    for name, seq in read_fasta_seqs(path, softmasked=softmasked).items():
        scored = sequence_gc(seq, softmasked)
        if scored is None:
            continue
        gc, length = scored
        out.append((gc, name, length))
    return out


def pair_gc_nearest(
    pos_gc: List[Tuple[float, str]],
    cand_gc: List[Tuple[float, str]],
    bin_width: float = GC_BIN_WIDTH,
) -> List[str]:
    """Greedy 1:1 GC matching: prefer candidates within bin_width, else nearest neighbor."""
    if not pos_gc or not cand_gc:
        return []
    cand_sorted = sorted(cand_gc, key=lambda x: x[0])
    gc_vals = [item[0] for item in cand_sorted]
    used = [False] * len(cand_sorted)
    matched: List[str] = []

    def pick_best(gc_p: float, max_diff: float) -> Optional[int]:
        idx = bisect_left(gc_vals, gc_p)
        best_idx: Optional[int] = None
        best_diff = float("inf")
        for offset in range(len(cand_sorted)):
            stop = True
            for j in (idx - offset, idx + offset):
                if j < 0 or j >= len(cand_sorted) or used[j]:
                    continue
                stop = False
                diff = abs(gc_vals[j] - gc_p)
                if diff > max_diff:
                    continue
                if diff < best_diff:
                    best_diff = diff
                    best_idx = j
                if diff == 0:
                    return best_idx
            if best_idx is not None and (best_diff == 0 or stop):
                break
        return best_idx

    for gc_p, _name in sorted(pos_gc, key=lambda x: x[0]):
        best_idx = pick_best(gc_p, bin_width)
        if best_idx is None:
            best_idx = pick_best(gc_p, float("inf"))
        if best_idx is None:
            continue
        used[best_idx] = True
        matched.append(cand_sorted[best_idx][1])
    return matched


def pair_gc_sorted(
    pos_gc: List[Tuple[float, str]],
    cand_gc: List[Tuple[float, str]],
    bin_width: float = GC_BIN_WIDTH,
) -> List[str]:
    return pair_gc_nearest(pos_gc, cand_gc, bin_width=bin_width)


def pair_gc_by_length(
    pos_gc: List[Tuple[float, str, int]],
    cand_gc: List[Tuple[float, str, int]],
    n_target: int,
) -> List[str]:
    pos_by_len: Dict[int, List[Tuple[float, str]]] = defaultdict(list)
    cand_by_len: Dict[int, List[Tuple[float, str]]] = defaultdict(list)
    for gc, name, length in pos_gc:
        pos_by_len[length].append((gc, name))
    for gc, name, length in cand_gc:
        cand_by_len[length].append((gc, name))

    available_lengths = sorted(cand_by_len)
    matched: List[str] = []
    used_cand: Set[str] = set()

    def nearest_len(target: int) -> Optional[int]:
        if not available_lengths:
            return None
        return min(available_lengths, key=lambda length: abs(length - target))

    for length in sorted(pos_by_len):
        pos_items = pos_by_len[length]
        cand_items = list(cand_by_len.get(length, []))
        if len(cand_items) < len(pos_items):
            alt = nearest_len(length)
            if alt is not None and alt != length:
                cand_items.extend(c for c in cand_by_len.get(alt, []) if c[1] not in used_cand)
        chunk = pair_gc_sorted(pos_items, cand_items)
        for name in chunk:
            if name in used_cand:
                continue
            used_cand.add(name)
            matched.append(name)
            if len(matched) >= n_target:
                return matched[:n_target]
    return matched[:n_target]


def gc_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "stdev": 0.0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def filter_bed_with_exclusion(
    candidate_bed: Path,
    exclusion_bed: Path,
    bedtools: str,
    out_bed: Path,
) -> None:
    proc = subprocess.run(
        [bedtools, "intersect", "-v", "-a", str(candidate_bed), "-b", str(exclusion_bed)],
        check=True,
        text=True,
        capture_output=True,
    )
    out_bed.write_text(proc.stdout, encoding="utf-8")


def generate_random_candidates(
    chrom_sizes_path: Path,
    lengths: Sequence[int],
    exclusion_bed: Path,
    bedtools: str,
    tmp: Path,
    prefix: str,
    multiplier: int = CANDIDATE_MULTIPLIER,
) -> Path:
    by_len = Counter(lengths)
    all_rows: List[str] = []
    for length, count in by_len.items():
        n_rand = max(count * multiplier, count + 50)
        proc = subprocess.run(
            [
                bedtools,
                "random",
                "-g",
                str(chrom_sizes_path),
                "-l",
                str(length),
                "-n",
                str(n_rand),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        all_rows.extend(line for line in proc.stdout.splitlines() if line.strip())

    raw_bed = tmp / f"{prefix}_rand_raw.bed"
    raw_bed.write_text("\n".join(all_rows) + ("\n" if all_rows else ""), encoding="utf-8")
    filtered = tmp / f"{prefix}_rand_filtered.bed"
    filter_bed_with_exclusion(raw_bed, exclusion_bed, bedtools, filtered)
    return filtered


def windows_to_bed(path: Path, windows: Sequence[Window]) -> None:
    write_bed(path, ((w.chrom, w.start, w.end, w.name) for w in windows))


def fetch_gc_for_bed(
    bed_path: Path,
    assembly_fa: Path,
    bedtools: str,
    tmp: Path,
    prefix: str,
    softmasked: bool = False,
) -> List[Tuple[float, str, int]]:
    fa_path = tmp / f"{prefix}.fa"
    run_cmd([bedtools, "getfasta", "-fi", str(assembly_fa), "-bed", str(bed_path), "-fo", str(fa_path)])
    return gc_from_fasta(fa_path, softmasked=softmasked)


def match_negatives_to_positives(
    positives: Sequence[Window],
    pos_bed: Path,
    candidate_bed: Path,
    assembly_fa: Path,
    bedtools: str,
    tmp: Path,
    prefix: str,
    n_target: int,
    softmasked: bool = False,
) -> Tuple[List[Window], List[float]]:
    pos_gc = fetch_gc_for_bed(pos_bed, assembly_fa, bedtools, tmp, f"{prefix}_pos", softmasked=softmasked)
    cand_gc = fetch_gc_for_bed(candidate_bed, assembly_fa, bedtools, tmp, f"{prefix}_cand", softmasked=softmasked)
    matched_names = pair_gc_by_length(pos_gc, cand_gc, n_target)
    name_set = set(matched_names)
    coord_lookup = {name: (gc, length) for gc, name, length in cand_gc}
    matched_windows: List[Window] = []
    gc_vals: List[float] = []
    for name in matched_names:
        chrom, start, end = bed_name_to_coords(name)
        matched_windows.append(Window(chrom, start, end, f"A_{len(matched_windows)}"))
        gc_vals.append(coord_lookup[name][0])
    return matched_windows, gc_vals


def te_overlap_fractions(
    windows: Sequence[Window],
    te_bed: Optional[Path],
    bedtools: str,
    tmp: Path,
    prefix: str,
) -> Tuple[List[float], bool]:
    if not te_bed or not te_bed.is_file():
        return [], False
    if not windows:
        return [], True
    win_bed = tmp / f"{prefix}_te_win.bed"
    windows_to_bed(win_bed, windows)
    try:
        proc = subprocess.run(
            [bedtools, "intersect", "-a", str(win_bed), "-b", str(te_bed), "-wo"],
            check=True,
            text=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError:
        return [], True
    overlap_bp: Dict[str, int] = defaultdict(int)
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        chrom, start_s, end_s = parts[0], parts[1], parts[2]
        overlap_bp[bed_name(chrom, int(start_s), int(end_s))] += int(parts[-1])
    fracs: List[float] = []
    for window in windows:
        key = bed_name(window.chrom, window.start, window.end)
        fracs.append(overlap_bp.get(key, 0) / window.length)
    return fracs, True


def build_a0(
    positives: Sequence[Window],
    exclusion_rows: Sequence[Tuple[str, int, int, str]],
    cfg: dict,
    bedtools: str,
    tmp: Path,
    assembly_fa: Path,
    softmasked: bool,
) -> Tuple[List[Window], List[float]]:
    n_target = int(len(positives) * TARGET_RATIO)
    pos_bed = tmp / "a0_pos.bed"
    excl_bed = tmp / "a0_excl.bed"
    windows_to_bed(pos_bed, positives)
    write_bed(excl_bed, exclusion_rows)
    lengths = [w.length for w in positives]
    cand_bed = generate_random_candidates(
        cfg["chrom_sizes"],
        lengths,
        excl_bed,
        bedtools,
        tmp,
        "a0",
    )
    return match_negatives_to_positives(
        positives,
        pos_bed,
        cand_bed,
        assembly_fa,
        bedtools,
        tmp,
        "a0",
        n_target,
        softmasked=softmasked,
    )


MAX_LENGTH_BINS = 40
MAX_TSS_CANDIDATES = 400_000


def length_bins(lengths: Sequence[int], max_bins: int = MAX_LENGTH_BINS) -> List[int]:
    counter = Counter(lengths)
    bins = [length for length, _count in counter.most_common(max_bins)]
    return bins or [200]


def dedupe_windows(windows: Sequence[Window]) -> List[Window]:
    seen: Set[Tuple[str, int, int]] = set()
    out: List[Window] = []
    for window in windows:
        key = (window.chrom, window.start, window.end)
        if key in seen:
            continue
        seen.add(key)
        out.append(window)
    return out


def build_tss_candidate_pool(
    genes: Sequence[Gene],
    length_values: Sequence[int],
    peak_gap_rows: Sequence[Tuple[str, int, int, str]],
    chrom_sizes: Dict[str, int],
) -> List[Window]:
    lengths = length_bins(length_values)
    gap_by_chrom: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for chrom, start, end, _name in peak_gap_rows:
        gap_by_chrom[chrom].append((start, end))
    candidates: List[Window] = []
    idx = 0
    for gene in genes:
        if gene.chrom not in chrom_sizes:
            continue
        chrom_len = chrom_sizes[gene.chrom]
        for length in lengths:
            half = length // 2
            start = max(0, gene.tss - half)
            end = start + length
            if end > chrom_len:
                end = chrom_len
                start = max(0, end - length)
            blocked = any(
                intervals_overlap(start, end, gs, ge)
                for gs, ge in gap_by_chrom.get(gene.chrom, [])
            )
            if blocked:
                continue
            candidates.append(Window(gene.chrom, start, end, f"tss_{idx}"))
            idx += 1
            if len(candidates) >= MAX_TSS_CANDIDATES:
                return dedupe_windows(candidates)
    return dedupe_windows(candidates)


def build_a1(
    positives: Sequence[Window],
    genes: Sequence[Gene],
    peak_gap_rows: Sequence[Tuple[str, int, int, str]],
    cfg: dict,
    bedtools: str,
    tmp: Path,
    assembly_fa: Path,
    softmasked: bool,
) -> Tuple[List[Window], List[float]]:
    n_target = int(len(positives) * TARGET_RATIO)
    lengths = [w.length for w in positives]
    candidates = build_tss_candidate_pool(genes, lengths, peak_gap_rows, load_chrom_sizes(cfg["chrom_sizes"]))
    if not candidates:
        log("WARNING: A1 candidate pool empty")
        return [], []
    cand_bed = tmp / "a1_candidates.bed"
    pos_bed = tmp / "a1_pos.bed"
    windows_to_bed(cand_bed, candidates)
    windows_to_bed(pos_bed, positives)
    return match_negatives_to_positives(
        positives,
        pos_bed,
        cand_bed,
        assembly_fa,
        bedtools,
        tmp,
        "a1",
        n_target,
        softmasked=softmasked,
    )


def shoulder_windows_for_peak(
    peak: Window,
    length: int,
    chrom_len: int,
    offset: int,
    gap: int,
) -> List[Window]:
    out: List[Window] = []
    left_end = peak.start - gap - offset
    left_start = left_end - length
    if left_start >= 0 and left_end > left_start:
        out.append(Window(peak.chrom, left_start, left_end, f"shL_{peak.name}"))
    right_start = peak.end + gap + offset
    right_end = right_start + length
    if right_end <= chrom_len and right_end > right_start:
        out.append(Window(peak.chrom, right_start, right_end, f"shR_{peak.name}"))
    return out


def nearest_peak(positive: Window, peaks_by_chrom: Dict[str, List[Window]]) -> Optional[Window]:
    chrom_peaks = peaks_by_chrom.get(positive.chrom, [])
    if not chrom_peaks:
        return None
    best = chrom_peaks[0]
    best_dist = 10**12
    mid = (positive.start + positive.end) // 2
    for peak in chrom_peaks:
        dist = min(abs(mid - peak.start), abs(mid - peak.end), abs(mid - (peak.start + peak.end) // 2))
        if dist < best_dist:
            best_dist = dist
            best = peak
    return best


def build_a2(
    positives: Sequence[Window],
    peaks: Sequence[Window],
    genes_by_chr: Dict[str, List[Gene]],
    te_bed: Optional[Path],
    cfg: dict,
    bedtools: str,
    tmp: Path,
    assembly_fa: Path,
    softmasked: bool,
    offset: int = SHOULDER_OFFSET,
    gap: int = SHOULDER_GAP,
) -> Tuple[List[Window], List[float], Dict[str, object]]:
    n_target = int(len(positives) * TARGET_RATIO)
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    peaks_by_chrom: Dict[str, List[Window]] = defaultdict(list)
    for peak in peaks:
        peaks_by_chrom[peak.chrom].append(peak)
    pos_te, te_ok = te_overlap_fractions(positives, te_bed, bedtools, tmp, "a2_pos")
    pos_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in positives]
    pos_gc_list = []
    pos_bed = tmp / "a2_pos.bed"
    windows_to_bed(pos_bed, positives)
    pos_gc_list = fetch_gc_for_bed(pos_bed, assembly_fa, bedtools, tmp, "a2_pos_gc", softmasked=softmasked)
    pos_gc_map = {name: gc for gc, name, _ in pos_gc_list}

    shoulder_candidates: List[Tuple[Window, int]] = []
    for i, positive in enumerate(positives):
        peak = nearest_peak(positive, peaks_by_chrom)
        if peak is None:
            continue
        for shoulder in shoulder_windows_for_peak(peak, positive.length, chrom_sizes[peak.chrom], offset, gap):
            shoulder_candidates.append((shoulder, i))

    if not shoulder_candidates:
        return [], [], {"offset": offset, "gap": gap}

    cand_bed = tmp / "a2_candidates.bed"
    windows_to_bed(cand_bed, [s for s, _ in shoulder_candidates])
    cand_gc_list = fetch_gc_for_bed(cand_bed, assembly_fa, bedtools, tmp, "a2_cand_gc", softmasked=softmasked)
    cand_gc_map = {name: (gc, length) for gc, name, length in cand_gc_list}
    cand_te, _ = te_overlap_fractions([s for s, _ in shoulder_candidates], te_bed, bedtools, tmp, "a2_cand")
    cand_dist = [distance_to_nearest_gene(s, genes_by_chr) for s, _ in shoulder_candidates]

    scored: List[Tuple[float, int]] = []
    for j, (shoulder, pos_idx) in enumerate(shoulder_candidates):
        key = bed_name(shoulder.chrom, shoulder.start, shoulder.end)
        gc_c = cand_gc_map.get(key, (0.0, shoulder.length))[0]
        pos_key = bed_name(positives[pos_idx].chrom, positives[pos_idx].start, positives[pos_idx].end)
        gc_p = pos_gc_map.get(pos_key, 0.0)
        te_p = pos_te[pos_idx] if pos_idx < len(pos_te) else 0.0
        te_c = cand_te[j] if j < len(cand_te) else 0.0
        dist_p = pos_dist[pos_idx]
        dist_c = cand_dist[j]
        score = abs(gc_c - gc_p) + abs(te_c - te_p) + abs(dist_c - dist_p) / 1000.0
        scored.append((score, j))

    scored.sort(key=lambda x: x[0])
    used_pos: Set[int] = set()
    matched: List[Window] = []
    gc_vals: List[float] = []
    for _score, j in scored:
        shoulder, pos_idx = shoulder_candidates[j]
        if pos_idx in used_pos:
            continue
        used_pos.add(pos_idx)
        matched.append(Window(shoulder.chrom, shoulder.start, shoulder.end, f"A2_{len(matched)}"))
        key = bed_name(shoulder.chrom, shoulder.start, shoulder.end)
        gc_vals.append(cand_gc_map.get(key, (0.0, shoulder.length))[0])
        if len(matched) >= n_target:
            break

    params = {
        "offset_bp": offset,
        "gap_bp": gap,
        "matching": ["gc", "te_overlap_fraction", "distance_to_gene"],
        "te_available": te_ok,
        "n_shoulder_candidates": len(shoulder_candidates),
    }
    return matched, gc_vals, params


def load_rbh_ath_to_partner(partner: str) -> Dict[str, str]:
    path = RBH_DIR / f"Ath_vs_{partner}.tsv.gz"
    mapping: Dict[str, str] = {}
    if not path.is_file():
        return mapping
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            ath = normalize_ath_gene(row.get("ath_gene", ""))
            partner_gene = row.get("ortholog_id", "").strip()
            if partner == "Cru":
                partner_gene = normalize_cru_gene(partner_gene)
            else:
                partner_gene = strip_isoform(partner_gene)
            if ath and partner_gene:
                mapping[ath] = partner_gene
    return mapping


def load_rbh_partner_to_ath(partner: str) -> Dict[str, str]:
    path = RBH_DIR / f"Ath_vs_{partner}.tsv.gz"
    mapping: Dict[str, str] = {}
    if not path.is_file():
        return mapping
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            ath = normalize_ath_gene(row.get("ath_gene", ""))
            partner_gene = row.get("ortholog_id", "").strip()
            if partner == "Cru":
                partner_gene = normalize_cru_gene(partner_gene)
            else:
                partner_gene = strip_isoform(partner_gene)
            if ath and partner_gene:
                mapping[partner_gene] = ath
    return mapping


def genes_with_proximal_acr_keys(
    acr_windows: Sequence[Window],
    genes_by_chr: Dict[str, List[Gene]],
    normalize_fn,
) -> Set[str]:
    keys: Set[str] = set()
    for acr in acr_windows:
        genes = genes_by_chr.get(acr.chrom, [])
        gene = nearest_gene(genes, (acr.start + acr.end) // 2, MAX_GENE_DIST_BP)
        if not gene:
            continue
        keys.add(normalize_fn(gene.gene_id))
        keys.add(strip_isoform(gene.gene_id))
    return keys


def load_partner_acr_windows(partner: str, cfg: Optional[dict] = None) -> List[Window]:
    if partner == "Cru" and cfg:
        return load_acr_peaks(cfg["acr_bed"], load_chrom_sizes(cfg["chrom_sizes"]))
    lu_path = LU_ATAC / f"{partner}_ACRs_proximal.tsv.gz"
    if not lu_path.is_file():
        return []
    chrom_sizes: Dict[str, int] = {}
    if partner == "Ath":
        chrom_sizes = load_chrom_sizes(SPECIES_CFG["Ath"]["chrom_sizes"])
    rows: List[Window] = []
    with gzip.open(lu_path, "rt", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if not line.strip() or line.startswith("chrom"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom, start_s, end_s = parts[0], parts[1], parts[2]
            start, end = int(start_s), int(end_s)
            rows.append(Window(chrom, start, end, f"lu_{partner}_{i}"))
    return rows


def build_a3(
    positives: Sequence[Window],
    ath_genes: Sequence[Gene],
    ath_genes_with_acr: Set[str],
    peak_gap_rows: Sequence[Tuple[str, int, int, str]],
    cfg: dict,
    bedtools: str,
    tmp: Path,
    partners: Sequence[str],
    assembly_fa: Path,
    softmasked: bool,
) -> Tuple[List[Window], List[float], Dict[str, object]]:
    n_target = int(len(positives) * TARGET_RATIO)
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    genes_by_chr = genes_by_chrom(ath_genes)
    ath_gene_map = {normalize_ath_gene(g.gene_id): g for g in ath_genes}

    partner_hits: Dict[str, Set[str]] = {}
    used_partners: List[str] = []
    for partner in partners:
        if partner == "Ath":
            continue
        partner_cfg = SPECIES_CFG.get(partner)
        partner_acrs = load_partner_acr_windows(partner, partner_cfg)
        if not partner_acrs:
            log(f"A3: skip partner {partner} — no ACR windows")
            continue
        if partner == "Cru" and partner_cfg:
            partner_genes = parse_gff_genes(partner_cfg["gff"])
            partner_genes_by_chr = genes_by_chrom(partner_genes)
            partner_keys = genes_with_proximal_acr_keys(
                partner_acrs, partner_genes_by_chr, normalize_cru_gene
            )
        elif LU_GFF.get(partner) and LU_GFF[partner].is_file():
            partner_genes = parse_gff_genes(LU_GFF[partner])
            partner_genes_by_chr = genes_by_chrom(partner_genes)
            partner_keys = genes_with_proximal_acr_keys(
                partner_acrs, partner_genes_by_chr, strip_isoform
            )
        else:
            log(f"A3: skip partner {partner} — no gene annotation for ACR mapping")
            continue
        partner_to_ath = load_rbh_partner_to_ath(partner)
        ath_with_partner_acr: Set[str] = set()
        for partner_gene, ath_gene in partner_to_ath.items():
            if partner_gene in partner_keys or any(k in partner_keys for k in (partner_gene, strip_isoform(partner_gene))):
                ath_with_partner_acr.add(normalize_ath_gene(ath_gene))
        if ath_with_partner_acr:
            partner_hits[partner] = ath_with_partner_acr
            used_partners.append(partner)
            log(f"A3: partner {partner} contributes {len(ath_with_partner_acr):,} Ath genes with ortholog ACR")

    combined_partner_acr_genes: Set[str] = set()
    for genes in partner_hits.values():
        combined_partner_acr_genes |= genes

    discordant_genes = sorted(
        g for g in combined_partner_acr_genes if g not in ath_genes_with_acr and g in ath_gene_map
    )
    log(f"A3: {len(discordant_genes):,} Ath genes accessible in partner but not Ath")

    lengths = length_bins([w.length for w in positives])
    candidates: List[Window] = []
    gap_by_chrom: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for chrom, start, end, _ in peak_gap_rows:
        gap_by_chrom[chrom].append((start, end))

    for gene_id in discordant_genes[: max(n_target * 3, 50_000)]:
        gene = ath_gene_map[gene_id]
        if gene.chrom not in chrom_sizes:
            continue
        chrom_len = chrom_sizes[gene.chrom]
        for length in lengths:
            half = length // 2
            start = max(0, gene.tss - half)
            end = start + length
            if end > chrom_len:
                end = chrom_len
                start = max(0, end - length)
            blocked = any(
                intervals_overlap(start, end, gs, ge) for gs, ge in gap_by_chrom.get(gene.chrom, [])
            )
            if blocked:
                continue
            candidates.append(Window(gene.chrom, start, end, f"a3_{gene_id}_{length}"))
            if len(candidates) >= MAX_TSS_CANDIDATES:
                break
        if len(candidates) >= MAX_TSS_CANDIDATES:
            break
    candidates = dedupe_windows(candidates)

    if not candidates:
        return [], [], {"partners": used_partners, "n_discordant_genes": len(discordant_genes)}

    cand_bed = tmp / "a3_candidates.bed"
    pos_bed = tmp / "a3_pos.bed"
    windows_to_bed(cand_bed, candidates)
    windows_to_bed(pos_bed, positives)
    matched, gc_vals = match_negatives_to_positives(
        positives,
        pos_bed,
        cand_bed,
        assembly_fa,
        bedtools,
        tmp,
        "a3",
        n_target,
        softmasked=softmasked,
    )
    meta = {
        "partners": used_partners,
        "n_discordant_genes": len(discordant_genes),
        "definition": "partner_proximal_acr_ath_gene_no_local_acr",
    }
    return matched, gc_vals, meta


def summarize_tier(
    tier: str,
    positives: Sequence[Window],
    negatives: Sequence[Window],
    pos_gc: List[float],
    neg_gc: List[float],
    pos_te: List[float],
    neg_te: List[float],
    pos_dist: List[float],
    neg_dist: List[float],
    te_available: bool,
    extra: Optional[dict] = None,
) -> dict:
    n_pos = len(positives)
    n_neg = len(negatives)
    ratio = n_neg / n_pos if n_pos else 0.0
    summary = {
        "tier": tier,
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "pos_neg_ratio": round(ratio, 4),
        "pos_gc": gc_stats(pos_gc),
        "neg_gc": gc_stats(neg_gc),
        "te_available": te_available,
    }
    if te_available and pos_te and neg_te:
        summary["pos_te_overlap"] = gc_stats(pos_te)
        summary["neg_te_overlap"] = gc_stats(neg_te)
    else:
        summary["te_note"] = "soft-fail: TE annotations unavailable"
    if pos_dist and neg_dist:
        summary["pos_dist_to_gene"] = gc_stats(pos_dist)
        summary["neg_dist_to_gene"] = gc_stats(neg_dist)
    if extra:
        summary.update(extra)
    return summary


def load_windows_from_bed_gz(path: Path) -> List[Window]:
    rows: List[Window] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[3] if len(parts) > 3 else f"neg_{i}"
            rows.append(Window(parts[0], int(parts[1]), int(parts[2]), name))
    return rows


def write_report(
    path: Path,
    species: str,
    summaries: List[dict],
    a2_params: dict,
    assembly_fa: Path,
    softmasked: bool,
    before_summaries: Optional[Dict[str, dict]] = None,
    rebuilt_tiers: Optional[Sequence[str]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gc_source = "softmasked unmasked bases" if softmasked else "full sequence"
    lines = [
        f"# ATAC negative tiers A0–A3 — {species}",
        "",
        f"**Generated:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Method summary",
        "",
        f"- **Positives:** `{SPECIES_CFG[species]['eval_regions'].relative_to(REPO_ROOT)}`",
        f"- **Called peaks / exclusion:** `{SPECIES_CFG[species]['acr_bed'].relative_to(REPO_ROOT)}` ±{EXCLUSION_FLANK} bp (A0) or ±{PEAK_GAP} bp gap (A1/A3)",
        f"- **GC source:** `{assembly_fa.relative_to(REPO_ROOT)}` ({gc_source})",
        f"- **GC matching:** ±{GC_BIN_WIDTH} bin, nearest-neighbor fallback, without replacement",
        f"- **Target pos:neg ratio:** {TARGET_RATIO}:1 per tier",
        f"- **GC pass threshold:** |mean_pos − mean_neg| < {GC_MATCH_THRESHOLD}",
    ]
    if rebuilt_tiers:
        skipped = [t for t in ALL_TIERS if t not in rebuilt_tiers]
        lines.append(f"- **Rebuilt tiers:** {', '.join(rebuilt_tiers)}")
        if skipped:
            lines.append(f"- **Unchanged tiers:** {', '.join(skipped)} (existing BED preserved)")
    lines.extend(
        [
            "",
            "## A2 shoulder parameters",
            "",
            "```json",
            json.dumps(a2_params, indent=2),
            "```",
            "",
            "## Tier sizes and ratios",
            "",
            "| tier | n_pos | n_neg | pos:neg | GC Δmean | pass |",
            "|------|-------|-------|---------|----------|------|",
        ]
    )
    for summary in summaries:
        gc_delta = abs(summary["pos_gc"]["mean"] - summary["neg_gc"]["mean"])
        passed = "yes" if gc_delta < GC_MATCH_THRESHOLD else "NO"
        lines.append(
            f"| {summary['tier']} | {summary['n_positives']:,} | {summary['n_negatives']:,} | "
            f"{summary['pos_neg_ratio']:.4f} | {gc_delta:.4f} | {passed} |"
        )

    if before_summaries:
        lines.extend(
            [
                "",
                "## Before / after GC (rebuilt tiers only)",
                "",
                "| tier | pos mean±sd | neg mean±sd (before) | neg mean±sd (after) |",
                "|------|-------------|----------------------|---------------------|",
            ]
        )
        for summary in summaries:
            tier = summary["tier"]
            before = before_summaries.get(tier)
            if not before:
                continue
            lines.append(
                f"| {tier} | {summary['pos_gc']['mean']:.4f}±{summary['pos_gc']['stdev']:.4f} | "
                f"{before['neg_gc']['mean']:.4f}±{before['neg_gc']['stdev']:.4f} | "
                f"{summary['neg_gc']['mean']:.4f}±{summary['neg_gc']['stdev']:.4f} |"
            )

    lines.extend(["", "## Matching variable distributions", ""])
    for summary in summaries:
        gc_delta = abs(summary["pos_gc"]["mean"] - summary["neg_gc"]["mean"])
        lines.extend(
            [
                f"### {summary['tier']}",
                "",
                f"- GC mean±sd (pos): {summary['pos_gc']['mean']:.4f} ± {summary['pos_gc']['stdev']:.4f}",
                f"- GC mean±sd (neg): {summary['neg_gc']['mean']:.4f} ± {summary['neg_gc']['stdev']:.4f}",
                f"- |ΔGC mean|: {gc_delta:.4f}",
            ]
        )
        if summary.get("te_available") and "pos_te_overlap" in summary:
            p = summary["pos_te_overlap"]
            n = summary["neg_te_overlap"]
            lines.append(
                f"- TE overlap fraction (pos): {p['mean']:.4f} ± {p['stdev']:.4f}; "
                f"(neg): {n['mean']:.4f} ± {n['stdev']:.4f}"
            )
        elif summary.get("te_note"):
            lines.append(f"- TE overlap: {summary['te_note']}")
        if "pos_dist_to_gene" in summary:
            p = summary["pos_dist_to_gene"]
            n = summary["neg_dist_to_gene"]
            lines.append(
                f"- Distance-to-gene bp (pos): {p['mean']:.1f} ± {p['stdev']:.1f}; "
                f"(neg): {n['mean']:.1f} ± {n['stdev']:.1f}"
            )
        if summary.get("partners"):
            lines.append(f"- A3 partners: {', '.join(summary['partners'])}")
        if summary.get("unchanged"):
            lines.append("- **Note:** tier left unchanged (existing BED preserved)")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def compute_pos_gc(
    positives: Sequence[Window],
    assembly_fa: Path,
    bedtools: str,
    tmp: Path,
    prefix: str,
    softmasked: bool = False,
) -> List[float]:
    pos_bed = tmp / f"{prefix}_all_pos.bed"
    windows_to_bed(pos_bed, positives)
    return [
        gc
        for gc, _name, _len in fetch_gc_for_bed(
            pos_bed, assembly_fa, bedtools, tmp, prefix, softmasked=softmasked
        )
    ]


def summarize_existing_tier(
    tier: str,
    positives: Sequence[Window],
    negatives: Sequence[Window],
    pos_gc: List[float],
    assembly_fa: Path,
    bedtools: str,
    tmp: Path,
    te_bed: Optional[Path],
    genes_by_chr: Dict[str, List[Gene]],
    te_available: bool,
    softmasked: bool,
    extra: Optional[dict] = None,
) -> dict:
    neg_bed = tmp / f"{tier}_existing_neg.bed"
    windows_to_bed(neg_bed, negatives)
    neg_gc = [
        gc
        for gc, _name, _len in fetch_gc_for_bed(
            neg_bed, assembly_fa, bedtools, tmp, f"{tier}_existing", softmasked=softmasked
        )
    ]
    pos_te, _ = te_overlap_fractions(positives, te_bed, bedtools, tmp, f"{tier}_pos_te")
    neg_te, _ = te_overlap_fractions(negatives, te_bed, bedtools, tmp, f"{tier}_neg_te")
    pos_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in positives]
    neg_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in negatives]
    summary = summarize_tier(
        tier,
        positives,
        negatives,
        pos_gc,
        neg_gc,
        pos_te,
        neg_te,
        pos_dist,
        neg_dist,
        te_available,
        extra=extra,
    )
    return summary


def build_species(
    species: str,
    bedtools: str,
    partners: Sequence[str],
    seed: int,
    tiers: Sequence[str],
    before_summaries: Optional[Dict[str, dict]] = None,
) -> Dict[str, object]:
    random.seed(seed)
    cfg = SPECIES_CFG[species]
    assembly_fa, softmasked = resolve_assembly_fa(cfg)
    log(f"{species}: GC from {assembly_fa} (softmasked={softmasked})")
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    positives = load_eval_regions(cfg["eval_regions"], chrom_sizes)
    if not positives:
        raise SystemExit(f"No positives loaded for {species} from {cfg['eval_regions']}")
    peaks = load_acr_peaks(cfg["acr_bed"], chrom_sizes)
    if not peaks:
        raise SystemExit(f"No called peaks for {species}")

    chrom_map = GFF_TO_ASM_CHROM if species == "Ath" else None
    genes = parse_gff_genes(cfg["gff"], chrom_map=chrom_map)
    genes_by_chr = genes_by_chrom(genes)
    ath_genes_with_acr = genes_with_proximal_acr_keys(peaks, genes_by_chr, normalize_ath_gene)

    exclusion_rows = build_exclusion_bed(peaks, chrom_sizes, EXCLUSION_FLANK)
    peak_gap_rows = build_peak_gap_exclusion(peaks, chrom_sizes, PEAK_GAP)
    te_bed = cfg.get("te_bed")
    te_available = bool(te_bed and Path(te_bed).is_file())

    out_dir = cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    tier_set = set(tiers)
    summaries_by_tier: Dict[str, dict] = {}
    results: Dict[str, object] = {"species": species, "n_positives": len(positives)}
    a2_params: dict = {}

    a2_params_path = out_dir / f"{species}_A2_params.json"
    if a2_params_path.is_file():
        a2_params = json.loads(a2_params_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix=f"atac_neg_{species}_") as tmpdir:
        tmp = Path(tmpdir)
        pos_gc_all = compute_pos_gc(
            positives, assembly_fa, bedtools, tmp, "pos_all", softmasked=softmasked
        )
        pos_te_all, _ = te_overlap_fractions(positives, te_bed, bedtools, tmp, "pos_all")
        pos_dist_all = [distance_to_nearest_gene(w, genes_by_chr) for w in positives]

        if "A0" in tier_set:
            log(f"{species} A0: building GC-matched random negatives")
            a0_negs, a0_gc = build_a0(
                positives, exclusion_rows, cfg, bedtools, tmp, assembly_fa, softmasked
            )
            a0_path = out_dir / f"{species}_A0.bed.gz"
            write_bed_gz(a0_path, ((w.chrom, w.start, w.end, w.name) for w in a0_negs))
            a0_te, _ = te_overlap_fractions(a0_negs, te_bed, bedtools, tmp, "a0_neg")
            a0_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in a0_negs]
            summaries_by_tier["A0"] = summarize_tier(
                "A0",
                positives,
                a0_negs,
                pos_gc_all,
                a0_gc,
                pos_te_all,
                a0_te,
                pos_dist_all,
                a0_dist,
                te_available,
            )
            results["A0"] = {
                "path": str(a0_path),
                "n_neg": len(a0_negs),
                "ratio": len(a0_negs) / len(positives),
            }
        elif (out_dir / f"{species}_A0.bed.gz").is_file():
            a0_negs = load_windows_from_bed_gz(out_dir / f"{species}_A0.bed.gz")
            summaries_by_tier["A0"] = summarize_existing_tier(
                "A0",
                positives,
                a0_negs,
                pos_gc_all,
                assembly_fa,
                bedtools,
                tmp,
                te_bed,
                genes_by_chr,
                te_available,
                softmasked,
                extra={"unchanged": True},
            )
            results["A0"] = {
                "path": str(out_dir / f"{species}_A0.bed.gz"),
                "n_neg": len(a0_negs),
                "ratio": len(a0_negs) / len(positives),
            }

        if "A1" in tier_set:
            log(f"{species} A1: TSS-proximal non-peak negatives")
            a1_negs, a1_gc = build_a1(
                positives, genes, peak_gap_rows, cfg, bedtools, tmp, assembly_fa, softmasked
            )
            a1_path = out_dir / f"{species}_A1.bed.gz"
            write_bed_gz(a1_path, ((w.chrom, w.start, w.end, w.name) for w in a1_negs))
            a1_te, _ = te_overlap_fractions(a1_negs, te_bed, bedtools, tmp, "a1_neg")
            a1_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in a1_negs]
            summaries_by_tier["A1"] = summarize_tier(
                "A1",
                positives,
                a1_negs,
                pos_gc_all,
                a1_gc,
                pos_te_all,
                a1_te,
                pos_dist_all,
                a1_dist,
                te_available,
            )
            results["A1"] = {
                "path": str(a1_path),
                "n_neg": len(a1_negs),
                "ratio": len(a1_negs) / len(positives),
            }
        elif (out_dir / f"{species}_A1.bed.gz").is_file():
            a1_negs = load_windows_from_bed_gz(out_dir / f"{species}_A1.bed.gz")
            summaries_by_tier["A1"] = summarize_existing_tier(
                "A1",
                positives,
                a1_negs,
                pos_gc_all,
                assembly_fa,
                bedtools,
                tmp,
                te_bed,
                genes_by_chr,
                te_available,
                softmasked,
                extra={"unchanged": True},
            )
            results["A1"] = {
                "path": str(out_dir / f"{species}_A1.bed.gz"),
                "n_neg": len(a1_negs),
                "ratio": len(a1_negs) / len(positives),
            }

        if "A2" in tier_set:
            log(f"{species} A2: peak-shoulder negatives")
            a2_negs, a2_gc, a2_params = build_a2(
                positives,
                peaks,
                genes_by_chr,
                te_bed,
                cfg,
                bedtools,
                tmp,
                assembly_fa,
                softmasked,
            )
            a2_path = out_dir / f"{species}_A2.bed.gz"
            write_bed_gz(a2_path, ((w.chrom, w.start, w.end, w.name) for w in a2_negs))
            a2_params_path.write_text(json.dumps(a2_params, indent=2), encoding="utf-8")
            a2_te, _ = te_overlap_fractions(a2_negs, te_bed, bedtools, tmp, "a2_neg")
            a2_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in a2_negs]
            summaries_by_tier["A2"] = summarize_tier(
                "A2",
                positives,
                a2_negs,
                pos_gc_all,
                a2_gc,
                pos_te_all,
                a2_te,
                pos_dist_all,
                a2_dist,
                te_available,
                extra={"a2_params": a2_params},
            )
            results["A2"] = {
                "path": str(a2_path),
                "n_neg": len(a2_negs),
                "ratio": len(a2_negs) / len(positives),
            }
        elif (out_dir / f"{species}_A2.bed.gz").is_file():
            a2_negs = load_windows_from_bed_gz(out_dir / f"{species}_A2.bed.gz")
            summaries_by_tier["A2"] = summarize_existing_tier(
                "A2",
                positives,
                a2_negs,
                pos_gc_all,
                assembly_fa,
                bedtools,
                tmp,
                te_bed,
                genes_by_chr,
                te_available,
                softmasked,
                extra={"unchanged": True, "a2_params": a2_params},
            )
            results["A2"] = {
                "path": str(out_dir / f"{species}_A2.bed.gz"),
                "n_neg": len(a2_negs),
                "ratio": len(a2_negs) / len(positives),
            }

        if "A3" in tier_set:
            log(f"{species} A3: cross-species discordant accessibility")
            a3_negs, a3_gc, a3_meta = build_a3(
                positives,
                genes,
                ath_genes_with_acr,
                peak_gap_rows,
                cfg,
                bedtools,
                tmp,
                partners,
                assembly_fa,
                softmasked,
            )
            a3_path = out_dir / f"{species}_A3.bed.gz"
            write_bed_gz(a3_path, ((w.chrom, w.start, w.end, w.name) for w in a3_negs))
            a3_te, _ = te_overlap_fractions(a3_negs, te_bed, bedtools, tmp, "a3_neg")
            a3_dist = [distance_to_nearest_gene(w, genes_by_chr) for w in a3_negs]
            summaries_by_tier["A3"] = summarize_tier(
                "A3",
                positives,
                a3_negs,
                pos_gc_all,
                a3_gc,
                pos_te_all,
                a3_te,
                pos_dist_all,
                a3_dist,
                te_available,
                extra=a3_meta,
            )
            results["A3"] = {
                "path": str(a3_path),
                "n_neg": len(a3_negs),
                "ratio": len(a3_negs) / len(positives),
                **a3_meta,
            }
        elif (out_dir / f"{species}_A3.bed.gz").is_file():
            a3_negs = load_windows_from_bed_gz(out_dir / f"{species}_A3.bed.gz")
            summaries_by_tier["A3"] = summarize_existing_tier(
                "A3",
                positives,
                a3_negs,
                pos_gc_all,
                assembly_fa,
                bedtools,
                tmp,
                te_bed,
                genes_by_chr,
                te_available,
                softmasked,
                extra={"unchanged": True},
            )
            results["A3"] = {
                "path": str(out_dir / f"{species}_A3.bed.gz"),
                "n_neg": len(a3_negs),
                "ratio": len(a3_negs) / len(positives),
            }

    summaries = [summaries_by_tier[t] for t in ALL_TIERS if t in summaries_by_tier]
    write_report(
        LOG_PATH,
        species,
        summaries,
        a2_params,
        assembly_fa,
        softmasked,
        before_summaries=before_summaries,
        rebuilt_tiers=list(tier_set),
    )
    return results


def find_bedtools(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    found = shutil.which("bedtools")
    if not found:
        raise SystemExit("bedtools not found; module load bio/bedtools2 or pass --bedtools")
    return found


def audit_before_tiers(
    species: str,
    tiers: Sequence[str],
    bedtools: str,
) -> Dict[str, dict]:
    cfg = SPECIES_CFG[species]
    assembly_fa, softmasked = resolve_assembly_fa(cfg)
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    positives = load_eval_regions(cfg["eval_regions"], chrom_sizes)
    chrom_map = GFF_TO_ASM_CHROM if species == "Ath" else None
    genes = parse_gff_genes(cfg["gff"], chrom_map=chrom_map)
    genes_by_chr = genes_by_chrom(genes)
    te_bed = cfg.get("te_bed")
    te_available = bool(te_bed and Path(te_bed).is_file())
    out_dir = cfg["out_dir"]
    before: Dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix=f"atac_audit_{species}_") as tmpdir:
        tmp = Path(tmpdir)
        pos_gc_all = compute_pos_gc(
            positives, assembly_fa, bedtools, tmp, "audit_pos", softmasked=softmasked
        )
        for tier in tiers:
            path = out_dir / f"{species}_{tier}.bed.gz"
            if not path.is_file():
                continue
            negs = load_windows_from_bed_gz(path)
            before[tier] = summarize_existing_tier(
                tier,
                positives,
                negs,
                pos_gc_all,
                assembly_fa,
                bedtools,
                tmp,
                te_bed,
                genes_by_chr,
                te_available,
                softmasked,
            )
    return before


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ATAC-native negative tiers A0–A3")
    parser.add_argument("--species", default="Ath", choices=sorted(SPECIES_CFG))
    parser.add_argument("--also-cru", action="store_true", help="Also build Cru tiers if clean")
    parser.add_argument("--bedtools", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tiers",
        default=",".join(ALL_TIERS),
        help="Comma-separated tiers to rebuild (others preserved if present)",
    )
    parser.add_argument(
        "--a3-partners",
        default=",".join(A3_PARTNERS),
        help="Comma-separated partner species codes for A3",
    )
    args = parser.parse_args()
    bedtools = find_bedtools(args.bedtools)
    partners = [p.strip() for p in args.a3_partners.split(",") if p.strip()]
    tiers = [t.strip().upper() for t in args.tiers.split(",") if t.strip()]
    bad = [t for t in tiers if t not in ALL_TIERS]
    if bad:
        raise SystemExit(f"Unknown tiers: {bad}; expected subset of {ALL_TIERS}")

    all_results = []
    for species in [args.species] + (["Cru"] if args.also_cru and args.species == "Ath" else []):
        log(f"=== Building ATAC negatives for {species} (tiers={','.join(tiers)}) ===")
        before_summaries = audit_before_tiers(species, tiers, bedtools)
        res = build_species(species, bedtools, partners, args.seed, tiers, before_summaries)
        all_results.append(res)
        for tier in ALL_TIERS:
            if tier not in res:
                continue
            info = res[tier]
            log(f"{species} {tier}: n_neg={info['n_neg']:,} ratio={info['ratio']:.4f} -> {info['path']}")
    log(f"Wrote report {LOG_PATH}")


if __name__ == "__main__":
    main()
