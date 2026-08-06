#!/usr/bin/env python3
"""Track B — N1/N2/N3 negative tiers + occlusion three-class set for Ath/Cru."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

SPECIES_CONFIG = {
    "Ath": {
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Ath/Ath.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Ath/Ath.chrom.sizes",
        "peaks": REPO_ROOT / "data/processed/tf_binding/Ath_peaks_normalized.tsv.gz",
        "n0": REPO_ROOT / "data/processed/tf_binding/Ath_N0_negatives.bed.gz",
        "n1": REPO_ROOT / "data/processed/tf_binding/Ath_N1_negatives.tsv.gz",
        "n2": REPO_ROOT / "data/processed/tf_binding/Ath_N2_negatives.tsv.gz",
        "n2_sn": REPO_ROOT / "data/processed/tf_binding/Ath_N2_snATAC_negatives.tsv.gz",
        "n3": REPO_ROOT / "data/processed/tf_binding/Ath_N3_negatives.tsv.gz",
    },
    "Cru": {
        "assembly_fa": REPO_ROOT / "data/ref/assemblies/Cru/Cru.fa",
        "chrom_sizes": REPO_ROOT / "data/ref/assemblies/Cru/Cru.chrom.sizes",
        "peaks": REPO_ROOT / "data/processed/tf_binding/Cru_peaks_normalized.tsv.gz",
        "n0": REPO_ROOT / "data/processed/tf_binding/Cru_N0_negatives.bed.gz",
        "n1": REPO_ROOT / "data/processed/tf_binding/Cru_N1_negatives.tsv.gz",
        "n2": REPO_ROOT / "data/processed/tf_binding/Cru_N2_negatives.tsv.gz",
        "n3": REPO_ROOT / "data/processed/tf_binding/Cru_N3_negatives.tsv.gz",
    },
}

LU_ATAC_PROXIMAL = REPO_ROOT / "data/processed/atac/lu"
RBH_ATH_DIR = REPO_ROOT / "data/ref/orthology/rbh_ath_anchored"
BOL_GFF = REPO_ROOT / "data/ref/assemblies/Bol/Bol.gff3"
MIN_RBH_GENE_MATCH_RATE = 0.05  # skip N3 when peak genes barely map to RBH

BREADTH_SPECIES = ["Aly", "Bol", "Fve", "Osa", "Ptr", "Sly", "Stu"]
for _sp in BREADTH_SPECIES:
    _base = REPO_ROOT / f"data/ref/assemblies/{_sp}"
    _tf = REPO_ROOT / "data/processed/tf_binding"
    SPECIES_CONFIG[_sp] = {
        "assembly_fa": _base / f"{_sp}.fa",
        "chrom_sizes": _base / f"{_sp}.chrom.sizes",
        "peaks": _tf / f"{_sp}_peaks_normalized.tsv.gz",
        "n0": _tf / f"{_sp}_N0_negatives.bed.gz",
        "n1": _tf / f"{_sp}_N1_negatives.tsv.gz",
        "n2": _tf / f"{_sp}_N2_negatives.tsv.gz",
        "n2_sn": _tf / f"{_sp}_N2_snATAC_negatives.tsv.gz",
        "n3": _tf / f"{_sp}_N3_negatives.tsv.gz",
        "lu_atac": LU_ATAC_PROXIMAL / f"{_sp}_ACRs_proximal.tsv.gz",
    }

JASPAR_DIR = REPO_ROOT / "data/raw/motifs/JASPAR2024_CORE_plants"
PLANTTFDB_MEME = REPO_ROOT / "data/raw/motifs/PlantTFDB_Ath_TF_binding_motifs.meme.gz"
ORTHOGROUPS = (
    REPO_ROOT / "data/ref/orthofinder/Brassicaceae5/Results_Brassicaceae5/Orthogroups/Orthogroups.tsv"
)
MOTIF_MANIFEST = REPO_ROOT / "data/manifests/motif_sources.tsv"
OCCLUSION_OUT = REPO_ROOT / "data/processed/tf_binding/occlusion_three_class.tsv.gz"
REPORT_OUT = REPO_ROOT / "data/logs/track_negatives_report.md"

ATH_BULK_ATAC = REPO_ROOT / "data/processed/atac/Ath_GSE128434_ACRs.bed.gz"
ATH_SNATAC_GLOB = "Ath_*_macs3_peaks.bed.gz"
CRU_SNATAC_GLOB = "Cru_*_macs3_peaks.bed.gz"
ATAC_DIR = REPO_ROOT / "data/processed/atac"

WINDOW_HALF = 256
WINDOW_LEN = WINDOW_HALF * 2
EXCLUSION_FLANK = 1000
CANDIDATE_MULTIPLIER = 3
N1_CANDIDATE_CAP = 120_000
N1_SCAN_MOTIFS_CAP = 100  # runtime limit; documented in report
PWM_SCAN_STEP = 4  # stride across 512bp window
PWM_THRESHOLD_BITS = 8.0  # log2 score cutoff per hit
MAX_JASPAR_MOTIFS = 805  # all CORE plants on disk
MAX_PLANTTFDB_MOTIFS = 200  # runtime cap; Ath only
N1_TARGET_RATIO = 1.0  # GC-matched to bound count when possible

LICENSE = {
    "JASPAR": "CC BY 4.0",
    "PlantTFDB": "CC BY-NC",
}

BASES = "ACGT"


@dataclass
class Motif:
    source: str
    motif_id: str
    name: str
    pwm: List[List[float]]  # rows = positions, cols = A,C,G,T
    license: str


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    log("RUN: " + " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def normalize_gene_id(gene: str) -> str:
    g = gene.strip()
    if not g:
        return g
    g = g.split()[0]
    return g.split(".")[0]


def normalize_partner_gene(species: str, gene: str) -> str:
    """Species-aware gene ID normalization for RBH ortholog matching."""
    g = gene.strip().split()[0]
    if not g:
        return g
    if species == "Ath":
        if re.match(r"^AT\dG\d{5}(\.\d+)?$", g):
            return g.split(".")[0]
        return g
    if species == "Ptr":
        return re.sub(r"\.\d+\.p$", "", g)
    if species == "Stu":
        return re.sub(r"\.v\d+\.\d+$", "", g)
    if g.startswith("LOC_Os") or (g.startswith("LOC") and re.match(r"^LOC\d+", g)):
        return g.split(".")[0]
    if g.startswith(("Solyc", "FvH4", "AL")):
        return g.split(".")[0]
    return g.split(".")[0]


def read_peaks(path: Path) -> List[dict]:
    rows: List[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows.append(row)
    return rows


def peak_window(row: dict, chrom_sizes: Dict[str, int]) -> Optional[Tuple[str, int, int, int]]:
    chrom = row["peak_chr"]
    if chrom not in chrom_sizes:
        return None
    try:
        start = int(row["peak_start"])
        end = int(row["peak_end"])
        abs_summit = int(row["abs_peak_summit"])
    except (TypeError, ValueError):
        return None
    chrom_len = chrom_sizes[chrom]
    if start < 0 or end > chrom_len:
        return None
    win_start = abs_summit - WINDOW_HALF
    win_end = abs_summit + WINDOW_HALF
    if win_start < 0 or win_end > chrom_len:
        return None
    return chrom, win_start, win_end, abs_summit


def exclusion_interval(row: dict, chrom_sizes: Dict[str, int]) -> Optional[Tuple[str, int, int]]:
    chrom = row["peak_chr"]
    if chrom not in chrom_sizes:
        return None
    try:
        start = int(row["peak_start"])
        end = int(row["peak_end"])
    except (TypeError, ValueError):
        return None
    chrom_len = chrom_sizes[chrom]
    ex_start = max(0, start - EXCLUSION_FLANK)
    ex_end = min(chrom_len, end + EXCLUSION_FLANK)
    return chrom, ex_start, ex_end


def write_bed(path: Path, rows: Iterable[Tuple[str, int, int, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        for chrom, start, end, name in rows:
            handle.write(f"{chrom}\t{start}\t{end}\t{name}\n")


def gc_from_fasta(path: Path) -> List[Tuple[float, str]]:
    out: List[Tuple[float, str]] = []
    name: Optional[str] = None
    seq_parts: List[str] = []

    def flush() -> None:
        nonlocal name, seq_parts
        if not name:
            return
        seq = "".join(seq_parts).upper()
        if len(seq) == WINDOW_LEN and "N" not in seq:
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
    pos_sorted = sorted(pos_gc, key=lambda x: x[0])
    cand_sorted = sorted(cand_gc, key=lambda x: x[0])
    n = min(len(pos_sorted), len(cand_sorted))
    return [cand_sorted[i][1] for i in range(n)]


def gc_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def parse_meme_pwm(path: Path, source: str, license_tag: str, limit: Optional[int] = None) -> List[Motif]:
    opener = gzip.open if str(path).endswith(".gz") else open
    motifs: List[Motif] = []
    motif_id = ""
    motif_name = ""
    pwm: List[List[float]] = []
    in_matrix = False

    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith("MOTIF "):
                if pwm and motif_id:
                    motifs.append(Motif(source, motif_id, motif_name, pwm, license_tag))
                    if limit and len(motifs) >= limit:
                        return motifs
                parts = line.split()
                motif_id = parts[1]
                motif_name = parts[2] if len(parts) > 2 else motif_id
                pwm = []
                in_matrix = False
            elif line.startswith("letter-probability matrix"):
                in_matrix = True
            elif in_matrix and line and (line[0].isdigit() or line[0] in " \t"):
                if not line.strip():
                    continue
                try:
                    vals = [float(x) for x in line.split()]
                except ValueError:
                    in_matrix = False
                    continue
                if len(vals) == 4:
                    pwm.append(vals)
                else:
                    in_matrix = False
            elif line.startswith("URL") or (line.startswith("MOTIF ") and pwm):
                in_matrix = False
        if pwm and motif_id:
            motifs.append(Motif(source, motif_id, motif_name, pwm, license_tag))
    return motifs[:limit] if limit else motifs


def parse_jaspar_dir(directory: Path, limit: int) -> List[Motif]:
    motifs: List[Motif] = []
    files = sorted(directory.glob("*.meme"))[:limit]
    for fp in files:
        for m in parse_meme_pwm(fp, "JASPAR", LICENSE["JASPAR"], limit=1):
            motifs.append(m)
    return motifs


def select_scan_motifs(all_motifs: Sequence[Motif], peaks: List[dict], cap: int) -> List[Motif]:
    """Prefer motifs tied to TFs observed in peaks; fill remainder from JASPAR then PlantTFDB."""
    tfs = {normalize_gene_id(r.get("tf", "")) for r in peaks}
    tfs |= {normalize_gene_id(r.get("gene", "")) for r in peaks}
    tf_upper = {t.upper() for t in tfs if t}

    def tf_match(m: Motif) -> bool:
        mid = m.motif_id.upper()
        mname = m.name.upper()
        return any(t in mid or t in mname or mid in t or mname in t for t in tf_upper)

    matched = [m for m in all_motifs if tf_match(m)]
    rest = [m for m in all_motifs if m not in matched]
    jaspar_rest = [m for m in rest if m.source == "JASPAR"]
    ptfdb_rest = [m for m in rest if m.source == "PlantTFDB"]
    ordered = matched + jaspar_rest + ptfdb_rest
    return ordered[:cap]


def pwm_log_odds_score(pwm: List[List[float]], seq: str) -> float:
    """Max log2 score across strands for a sequence."""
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
    """IUPAC-free consensus k-mers for fast prefilter."""
    bases = "ACGT"
    consensus = "".join(bases[row.index(max(row))] for row in pwm)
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


def build_motif_index(motifs: Sequence[Motif]) -> Tuple[List[Motif], Dict[str, List[int]]]:
    index: Dict[str, List[int]] = defaultdict(list)
    for i, motif in enumerate(motifs):
        for mer in pwm_consensus_kmers(motif.pwm):
            index[mer].append(i)
    return list(motifs), index


def best_motif_hit_indexed(seq: str, motifs: Sequence[Motif], index: Dict[str, List[int]]) -> Optional[Tuple[Motif, float]]:
    candidate_ids: Set[int] = set()
    for i in range(len(seq) - 7):
        mer = seq[i : i + 8]
        if mer in index:
            candidate_ids.update(index[mer])
    if not candidate_ids:
        return None
    best: Optional[Tuple[Motif, float]] = None
    for mid in candidate_ids:
        motif = motifs[mid]
        score = pwm_log_odds_score(motif.pwm, seq)
        if score >= PWM_THRESHOLD_BITS and (best is None or score > best[1]):
            best = (motif, score)
    return best


def read_fasta_seqs(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    parts: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(parts).upper()
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
        if name:
            seqs[name] = "".join(parts).upper()
    return seqs


def bed_name_to_coords(name: str) -> Tuple[str, int, int]:
    chrom, rest = name.split(":", 1)
    start_s, end_s = rest.split("-", 1)
    return chrom, int(start_s), int(end_s)


def generate_candidates_bed(
    chrom_sizes: Path,
    exclusion_bed: Path,
    n_target: int,
    bedtools: str,
    tmp: Path,
    prefix: str,
) -> Path:
    rand_bed = tmp / f"{prefix}_rand.bed"
    cand_bed = tmp / f"{prefix}_cand.bed"
    n_rand = min(n_target * CANDIDATE_MULTIPLIER, N1_CANDIDATE_CAP)
    proc = subprocess.run(
        [bedtools, "random", "-g", str(chrom_sizes), "-l", str(WINDOW_LEN), "-n", str(n_rand)],
        check=True,
        text=True,
        capture_output=True,
    )
    rand_bed.write_text(proc.stdout, encoding="utf-8")
    proc = subprocess.run(
        [bedtools, "intersect", "-v", "-a", str(rand_bed), "-b", str(exclusion_bed)],
        check=True,
        text=True,
        capture_output=True,
    )
    cand_bed.write_text(proc.stdout, encoding="utf-8")
    return cand_bed


def load_atac_windows(
    atac_paths: Sequence[Path],
    chrom_sizes: Dict[str, int],
    exclusion_bed: Path,
    bedtools: str,
    tmp: Path,
    prefix: str,
) -> Path:
    """Center 512bp on ATAC peak midpoint; filter with bedtools intersect -v."""
    raw_bed = tmp / f"{prefix}_atac_raw.bed"
    filtered = tmp / f"{prefix}_atac_cand.bed"
    rows: List[Tuple[str, int, int, str]] = []
    seen: Set[Tuple[str, int, int]] = set()
    idx = 0
    for ap in atac_paths:
        opener = gzip.open if str(ap).endswith(".gz") else open
        with opener(ap, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip() or line.startswith("chrom"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                chrom, start_s, end_s = parts[0], parts[1], parts[2]
                if chrom not in chrom_sizes:
                    continue
                try:
                    start, end = int(start_s), int(end_s)
                except ValueError:
                    continue
                if len(parts) >= 4:
                    try:
                        center_val = int(parts[3])
                        center = center_val if start <= center_val <= end else (start + end) // 2
                    except ValueError:
                        center = (start + end) // 2
                else:
                    center = (start + end) // 2
                win_start = center - WINDOW_HALF
                win_end = center + WINDOW_HALF
                if win_start < 0 or win_end > chrom_sizes[chrom]:
                    continue
                key = (chrom, win_start, win_end)
                if key in seen:
                    continue
                seen.add(key)
                rows.append((chrom, win_start, win_end, f"atac_{idx}"))
                idx += 1
    write_bed(raw_bed, rows)
    proc = subprocess.run(
        [bedtools, "intersect", "-v", "-a", str(raw_bed), "-b", str(exclusion_bed)],
        check=True,
        text=True,
        capture_output=True,
    )
    filtered.write_text(proc.stdout, encoding="utf-8")
    return filtered


def merge_beds(paths: Sequence[Path], out: Path, bedtools: str) -> Path:
    if len(paths) == 1:
        shutil.copy(paths[0], out)
        return out
    inputs = [str(p) for p in paths]
    proc = subprocess.run(
        [bedtools, "merge", "-i", "/dev/stdin"],
        input="\n".join(
            line
            for p in paths
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ),
        check=True,
        text=True,
        capture_output=True,
    )
    # merge collapses intervals; re-window to 512 centered
    rows: List[Tuple[str, int, int, str]] = []
    for i, line in enumerate(proc.stdout.splitlines()):
        chrom, s, e = line.split("\t")[:3]
        center = (int(s) + int(e)) // 2
        rows.append((chrom, center - WINDOW_HALF, center + WINDOW_HALF, f"m_{i}"))
    write_bed(out, rows)
    return out


def build_exclusion_bed(peaks: List[dict], chrom_sizes: Dict[str, int], path: Path) -> None:
    rows: List[Tuple[str, int, int, str]] = []
    for i, row in enumerate(peaks):
        ex = exclusion_interval(row, chrom_sizes)
        if ex:
            rows.append((ex[0], ex[1], ex[2], f"ex_{i}"))
    write_bed(path, rows)


def build_pos_bed(peaks: List[dict], chrom_sizes: Dict[str, int], path: Path) -> List[dict]:
    rows: List[Tuple[str, int, int, str]] = []
    valid: List[dict] = []
    for i, row in enumerate(peaks):
        w = peak_window(row, chrom_sizes)
        if w:
            rows.append((w[0], w[1], w[2], f"pos_{i}"))
            valid.append(row)
    write_bed(path, rows)
    return valid


def write_tsv_gz(path: Path, fieldnames: Sequence[str], records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)
            n += 1
    return n


def build_n1(
    species: str,
    bedtools: str,
    motifs: Sequence[Motif],
    tmp: Path,
) -> Tuple[int, List[float], Dict[str, object]]:
    cfg = SPECIES_CONFIG[species]
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    peaks = read_peaks(cfg["peaks"])
    scan_motifs = select_scan_motifs(motifs, peaks, N1_SCAN_MOTIFS_CAP)
    n_pos = len([p for p in peaks if peak_window(p, chrom_sizes)])

    excl_bed = tmp / f"{species}_excl.bed"
    pos_bed = tmp / f"{species}_pos.bed"
    build_exclusion_bed(peaks, chrom_sizes, excl_bed)
    build_pos_bed(peaks, chrom_sizes, pos_bed)

    cand_random = generate_candidates_bed(
        cfg["chrom_sizes"], excl_bed, n_pos, bedtools, tmp, f"{species}_n1"
    )
    cand_bed = tmp / f"{species}_n1_all_cand.bed"
    shutil.copy(cand_random, cand_bed)

    cand_fa = tmp / f"{species}_n1_cand.fa"
    pos_fa = tmp / f"{species}_n1_pos.fa"
    run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(cand_bed), "-fo", str(cand_fa)])
    run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(pos_bed), "-fo", str(pos_fa)])

    pos_gc = gc_from_fasta(pos_fa)
    cand_seqs = read_fasta_seqs(cand_fa)
    motif_list, motif_index = build_motif_index(scan_motifs)
    log(f"N1 {species}: scanning {len(cand_seqs):,} candidates with {len(scan_motifs)} motifs (k-mer indexed)...")
    hits: List[dict] = []
    for i, (name, seq) in enumerate(cand_seqs.items()):
        if len(seq) != WINDOW_LEN or "N" in seq:
            continue
        hit = best_motif_hit_indexed(seq, motif_list, motif_index)
        if hit is None:
            continue
        motif, score = hit
        chrom, start, end = bed_name_to_coords(name)
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        hits.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "gc": gc,
                "motif_source": motif.source,
                "motif_id": motif.motif_id,
                "motif_name": motif.name,
                "license": motif.license,
                "pwm_score": f"{score:.3f}",
                "name": name,
            }
        )
        if (i + 1) % 5000 == 0:
            log(f"  ... scanned {i+1:,}, hits {len(hits):,}")

    target_n = int(n_pos * N1_TARGET_RATIO)
    hit_gc = [(h["gc"], h["name"]) for h in hits]
    matched_names = set(pair_gc_sorted(pos_gc, hit_gc))
    matched_hits = [h for h in hits if h["name"] in matched_names][:target_n]

    fieldnames = [
        "chrom",
        "start",
        "end",
        "motif_source",
        "motif_id",
        "motif_name",
        "license",
        "pwm_score",
    ]
    n_out = write_tsv_gz(
        cfg["n1"],
        fieldnames,
        (
            {k: row[k] for k in fieldnames}
            for row in matched_hits
        ),
    )
    gc_vals = [h["gc"] for h in matched_hits]
    meta = {
        "n_candidates_scanned": len(cand_seqs),
        "n_motif_hits": len(hits),
        "n_output": n_out,
        "n_motifs_scanned": len(scan_motifs),
        "n_motifs_total": len(motifs),
        "pwm_threshold_bits": PWM_THRESHOLD_BITS,
        "scanner": "simple_pwm_log_odds (FIMO not available)",
    }
    return n_out, gc_vals, meta


def build_n2_track(
    species: str,
    atac_paths: Sequence[Path],
    assay_source: str,
    out_path: Path,
    bedtools: str,
    tmp: Path,
    tag: str,
) -> Tuple[int, List[float]]:
    cfg = SPECIES_CONFIG[species]
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
    peaks = read_peaks(cfg["peaks"])
    excl_bed = tmp / f"{species}_{tag}_excl.bed"
    build_exclusion_bed(peaks, chrom_sizes, excl_bed)

    atac_cand = load_atac_windows(atac_paths, chrom_sizes, excl_bed, bedtools, tmp, f"{species}_{tag}")
    cand_fa = tmp / f"{species}_{tag}_fa.fa"
    run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(atac_cand), "-fo", str(cand_fa)])

    records: List[dict] = []
    gc_vals: List[float] = []
    for name, seq in read_fasta_seqs(cand_fa).items():
        if len(seq) != WINDOW_LEN or "N" in seq:
            continue
        chrom, start, end = bed_name_to_coords(name)
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        gc_vals.append(gc)
        records.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "assay_source": assay_source,
                "gc": f"{gc:.4f}",
            }
        )

    fieldnames = ["chrom", "start", "end", "assay_source", "gc"]
    n_out = write_tsv_gz(out_path, fieldnames, ({k: r[k] for k in fieldnames} for r in records))
    return n_out, gc_vals


def load_rbh_sp_to_ath(partner_sp: str) -> Dict[str, str]:
    path = RBH_ATH_DIR / f"Ath_vs_{partner_sp}.tsv.gz"
    if not path.is_file():
        raise FileNotFoundError(path)
    mapping: Dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            sp_gene = normalize_partner_gene(partner_sp, row["ortholog_id"])
            ath_gene = normalize_partner_gene("Ath", row["ath_gene"])
            if sp_gene and ath_gene:
                mapping[sp_gene] = ath_gene
    if partner_sp == "Bol" and BOL_GFF.is_file():
        mapping = augment_bol_sp_to_ath(mapping, BOL_GFF)
    return mapping


def build_bol_loc_to_rna_bridge(gff_path: Path) -> Dict[str, Set[str]]:
    """LOC* gene IDs from peaks -> rna-XM_* transcript IDs (RBH ortholog_id space)."""
    loc_to_rna: Dict[str, Set[str]] = defaultdict(set)
    with gff_path.open(encoding="utf-8") as handle:
        for line in handle:
            if "\tmRNA\t" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            attrs = parts[8]
            m_gene = re.search(r"gene=([^;]+)", attrs)
            m_id = re.search(r"ID=([^;]+)", attrs)
            if m_gene and m_id:
                loc_to_rna[m_gene.group(1)].add(m_id.group(1))
    return loc_to_rna


def augment_bol_sp_to_ath(sp_to_ath: Dict[str, str], gff_path: Path) -> Dict[str, str]:
    """Bridge Bol peak gene LOC* -> rna-XM_* -> Ath via RBH."""
    augmented = dict(sp_to_ath)
    loc_to_rna = build_bol_loc_to_rna_bridge(gff_path)
    for loc, rna_ids in loc_to_rna.items():
        loc_key = normalize_partner_gene("Bol", loc)
        if loc_key in augmented:
            continue
        for rna in rna_ids:
            rna_key = normalize_partner_gene("Bol", rna)
            ath = sp_to_ath.get(rna_key)
            if ath:
                augmented[loc_key] = ath
                break
    return augmented


def rbh_peak_gene_match_rate(species: str, peaks: List[dict], sp_to_ath: Dict[str, str]) -> float:
    genes = {normalize_partner_gene(species, row.get("gene", "")) for row in peaks}
    genes.discard("")
    if not genes:
        return 0.0
    matched = sum(1 for g in genes if g in sp_to_ath)
    return matched / len(genes)


def atac_chrom_overlap(atac_path: Path, chrom_sizes: Dict[str, int]) -> Tuple[float, int, int]:
    """Return (overlap_fraction, n_atac_chroms, n_overlap)."""
    atac_chroms: Set[str] = set()
    opener = gzip.open if str(atac_path).endswith(".gz") else open
    with opener(atac_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("chrom"):
                continue
            parts = line.rstrip("\n").split("\t")
            if parts:
                atac_chroms.add(parts[0])
    if not atac_chroms:
        return 0.0, 0, 0
    overlap = atac_chroms & set(chrom_sizes)
    return len(overlap) / len(atac_chroms), len(atac_chroms), len(overlap)


def build_partner_bound_keys_rbh(
    partner: str,
    peaks: List[dict],
    sp_to_ath: Optional[Dict[str, str]] = None,
) -> Set[Tuple[str, str]]:
    keys: Set[Tuple[str, str]] = set()
    for row in peaks:
        tf = normalize_gene_id(row.get("tf", ""))
        if not tf:
            continue
        if partner == "Ath":
            gene = normalize_partner_gene("Ath", row.get("gene", ""))
            if gene:
                keys.add((tf, gene))
        else:
            assert sp_to_ath is not None
            sp_gene = normalize_partner_gene(partner, row.get("gene", ""))
            ath_gene = sp_to_ath.get(sp_gene)
            if ath_gene:
                keys.add((tf, ath_gene))
    return keys


def build_n3_rbh(
    species: str,
    partner: str,
    bedtools: str,
    tmp: Path,
    out_path: Optional[Path] = None,
    write_output: bool = True,
) -> Tuple[int, List[float], Dict[str, object]]:
    """Cross-species negatives via Ath-anchored RBH gene mapping."""
    cfg = SPECIES_CONFIG[species]
    out = out_path or cfg["n3"]
    peaks = read_peaks(cfg["peaks"])
    partner_peaks = read_peaks(SPECIES_CONFIG[partner]["peaks"])
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])

    if species == "Ath":
        sp_to_ath = load_rbh_sp_to_ath(partner)
        match_rate = rbh_peak_gene_match_rate(partner, partner_peaks, sp_to_ath)
        partner_keys = build_partner_bound_keys_rbh(partner, partner_peaks, sp_to_ath)
        map_species = partner
    elif partner == "Ath":
        sp_to_ath = load_rbh_sp_to_ath(species)
        match_rate = rbh_peak_gene_match_rate(species, peaks, sp_to_ath)
        partner_keys = build_partner_bound_keys_rbh("Ath", partner_peaks)
        map_species = species
    else:
        raise ValueError(f"RBH N3 requires Ath as one partner; got {species} vs {partner}")

    records: List[dict] = []
    gc_vals: List[float] = []
    cand_rows: List[Tuple[str, int, int, str]] = []
    meta_rows: List[dict] = []
    n_mapped = 0
    n_unmapped = 0

    for i, row in enumerate(peaks):
        tf = normalize_gene_id(row.get("tf", ""))
        if not tf:
            continue
        if species == "Ath":
            ath_gene = normalize_partner_gene("Ath", row.get("gene", ""))
            if not ath_gene:
                continue
            rbh_key = (tf, ath_gene)
        else:
            sp_gene = normalize_partner_gene(map_species, row.get("gene", ""))
            ath_gene = sp_to_ath.get(sp_gene)
            if not ath_gene:
                n_unmapped += 1
                continue
            n_mapped += 1
            rbh_key = (tf, ath_gene)
        if rbh_key in partner_keys:
            continue
        w = peak_window(row, chrom_sizes)
        if not w:
            continue
        chrom, start, end, _summit = w
        cand_rows.append((chrom, start, end, f"n3_{i}"))
        meta_rows.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "tf": tf,
                "gene": row.get("gene", ""),
                "orthogroup": row.get("orthogroup", ""),
                "partner_species": partner,
                "definition": f"bound_in_{species}_ortholog_unbound_in_{partner}",
            }
        )

    fieldnames = [
        "chrom",
        "start",
        "end",
        "tf",
        "gene",
        "orthogroup",
        "partner_species",
        "definition",
        "gc",
    ]
    if not cand_rows:
        if write_output:
            write_tsv_gz(out, fieldnames, [])
        return 0, [], {
            "partner_bound_keys": len(partner_keys),
            "rbh_gene_match_rate": match_rate,
            "n_mapped_genes": n_mapped,
            "n_unmapped_genes": n_unmapped,
        }

    bed_path = tmp / f"{species}_n3_{partner}.bed"
    write_bed(bed_path, cand_rows)
    fa_path = tmp / f"{species}_n3_{partner}.fa"
    run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(bed_path), "-fo", str(fa_path)])
    seqs = read_fasta_seqs(fa_path)

    for meta, (chrom, start, end, name) in zip(meta_rows, cand_rows):
        bed_name = f"{chrom}:{start}-{end}"
        seq = seqs.get(bed_name, seqs.get(name, ""))
        if len(seq) != WINDOW_LEN or "N" in seq:
            continue
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        gc_vals.append(gc)
        records.append({**meta, "gc": f"{gc:.4f}"})

    n_out = write_tsv_gz(out, fieldnames, records) if write_output else len(records)
    return n_out, gc_vals, {
        "partner_bound_keys": len(partner_keys),
        "rbh_gene_match_rate": match_rate,
        "n_candidates": len(cand_rows),
        "n_mapped_genes": n_mapped,
        "n_unmapped_genes": n_unmapped,
    }


def build_n3(species: str, other: str, bedtools: str, tmp: Path) -> Tuple[int, List[float], Dict[str, object]]:
    """Cross-species negatives: bound in `species`, ortholog locus unbound in `other`."""
    cfg = SPECIES_CONFIG[species]
    other_peaks = read_peaks(SPECIES_CONFIG[other]["peaks"])
    peaks = read_peaks(cfg["peaks"])
    chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])

    other_keys: Set[Tuple[str, str]] = set()
    for row in other_peaks:
        og = row.get("orthogroup", "").strip()
        tf = normalize_gene_id(row.get("tf", ""))
        if og and tf:
            other_keys.add((og, tf))

    records: List[dict] = []
    gc_vals: List[float] = []
    fa = cfg["assembly_fa"]
    # batch sequence fetch via temp bed
    cand_rows: List[Tuple[str, int, int, str]] = []
    meta_rows: List[dict] = []

    for i, row in enumerate(peaks):
        og = row.get("orthogroup", "").strip()
        tf = normalize_gene_id(row.get("tf", ""))
        if not og or not tf:
            continue
        if (og, tf) in other_keys:
            continue  # ortholog bound in other species — not N3
        w = peak_window(row, chrom_sizes)
        if not w:
            continue
        chrom, start, end, summit = w
        cand_rows.append((chrom, start, end, f"n3_{i}"))
        meta_rows.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "tf": tf,
                "gene": row.get("gene", ""),
                "orthogroup": og,
                "partner_species": other,
                "definition": f"bound_in_{species}_ortholog_unbound_in_{other}",
            }
        )

    if not cand_rows:
        write_tsv_gz(cfg["n3"], ["chrom", "start", "end", "tf", "gene", "orthogroup", "partner_species", "definition"], [])
        return 0, [], {"other_bound_keys": len(other_keys)}

    bed_path = tmp / f"{species}_n3.bed"
    write_bed(bed_path, cand_rows)
    fa_path = tmp / f"{species}_n3.fa"
    run_cmd([bedtools, "getfasta", "-fi", str(fa), "-bed", str(bed_path), "-fo", str(fa_path)])
    seqs = read_fasta_seqs(fa_path)

    for meta, (chrom, start, end, name) in zip(meta_rows, cand_rows):
        bed_name = f"{chrom}:{start}-{end}"
        seq = seqs.get(bed_name, seqs.get(name, ""))
        if len(seq) != WINDOW_LEN or "N" in seq:
            continue
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        gc_vals.append(gc)
        records.append({**meta, "gc": f"{gc:.4f}"})

    fieldnames = [
        "chrom",
        "start",
        "end",
        "tf",
        "gene",
        "orthogroup",
        "partner_species",
        "definition",
        "gc",
    ]
    n_out = write_tsv_gz(cfg["n3"], fieldnames, records)
    return n_out, gc_vals, {"other_bound_keys": len(other_keys), "n_candidates": len(cand_rows)}


def build_occlusion(
    species_list: Sequence[str],
    n1_records: Dict[str, List[dict]],
    bedtools: str,
    tmp: Path,
) -> Tuple[int, Dict[str, int]]:
    """Three-class set: bound, unbound-motif (GC-matched), background."""
    all_rows: List[dict] = []
    class_counts: Counter = Counter()

    for species in species_list:
        cfg = SPECIES_CONFIG[species]
        chrom_sizes = load_chrom_sizes(cfg["chrom_sizes"])
        peaks = read_peaks(cfg["peaks"])
        excl_bed = tmp / f"{species}_occ_excl.bed"
        pos_bed = tmp / f"{species}_occ_pos.bed"
        build_exclusion_bed(peaks, chrom_sizes, excl_bed)
        valid = build_pos_bed(peaks, chrom_sizes, pos_bed)

        pos_fa = tmp / f"{species}_occ_pos.fa"
        run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(pos_bed), "-fo", str(pos_fa)])
        pos_gc_list = gc_from_fasta(pos_fa)
        pos_gc_map = {name: gc for gc, name in pos_gc_list}

        n_bound = min(5000, len(valid))
        bound_sample = valid[:n_bound]

        for row in bound_sample:
            w = peak_window(row, chrom_sizes)
            if not w:
                continue
            chrom, start, end, _ = w
            name = f"{chrom}:{start}-{end}"
            gc = pos_gc_map.get(name, 0.0)
            all_rows.append(
                {
                    "species": species,
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "label": "bound",
                    "gc": f"{gc:.4f}",
                }
            )
            class_counts["bound"] += 1

        # background from N0-style random GC-matched
        bg_cand = generate_candidates_bed(cfg["chrom_sizes"], excl_bed, n_bound, bedtools, tmp, f"{species}_occ_bg")
        bg_fa = tmp / f"{species}_occ_bg.fa"
        run_cmd([bedtools, "getfasta", "-fi", str(cfg["assembly_fa"]), "-bed", str(bg_cand), "-fo", str(bg_fa)])
        bg_gc = gc_from_fasta(bg_fa)
        bg_names = pair_gc_sorted(pos_gc_list[:n_bound], bg_gc)
        for nm in bg_names[:n_bound]:
            chrom, start, end = bed_name_to_coords(nm)
            gc = next((g for g, n in bg_gc if n == nm), 0.0)
            all_rows.append(
                {
                    "species": species,
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "label": "background",
                    "gc": f"{gc:.4f}",
                }
            )
            class_counts["background"] += 1

        # unbound-motif from N1 output (already GC-matched)
        n1_path = cfg["n1"]
        if n1_path.exists():
            with gzip.open(n1_path, "rt", encoding="utf-8") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                n1_rows = list(reader)
            for row in n1_rows[:n_bound]:
                all_rows.append(
                    {
                        "species": species,
                        "chrom": row["chrom"],
                        "start": row["start"],
                        "end": row["end"],
                        "label": "unbound-motif",
                        "gc": "",
                        "motif_source": row.get("motif_source", ""),
                        "motif_id": row.get("motif_id", ""),
                    }
                )
                class_counts["unbound-motif"] += 1

    fieldnames = ["species", "chrom", "start", "end", "label", "gc", "motif_source", "motif_id"]
    n_out = write_tsv_gz(OCCLUSION_OUT, fieldnames, all_rows)
    return n_out, dict(class_counts)


def write_motif_manifest(motifs: Sequence[Motif]) -> None:
    MOTIF_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MOTIF_MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["motif_source", "motif_id", "motif_name", "license", "origin_path"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for m in motifs:
            origin = JASPAR_DIR if m.source == "JASPAR" else PLANTTFDB_MEME
            writer.writerow(
                {
                    "motif_source": m.source,
                    "motif_id": m.motif_id,
                    "motif_name": m.name,
                    "license": m.license,
                    "origin_path": str(origin),
                }
            )


def write_report(stats: Dict[str, object]) -> None:
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track B — negative tiers N1/N2/N3 + occlusion report",
        "",
        f"**Date:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Methods summary",
        "",
        "### N1 — unbound-motif",
        "- Motif hits in 512 bp windows **not** overlapping TF bound peaks (±1000 bp).",
        "- **Primary:** JASPAR2024 CORE plants (`data/raw/motifs/JASPAR2024_CORE_plants/`).",
        "- **Secondary:** PlantTFDB Ath motifs (`PlantTFDB_Ath_TF_binding_motifs.meme.gz`, Ath only).",
        f"- Scanner: simple PWM log-odds (FIMO unavailable); threshold = {PWM_THRESHOLD_BITS} bits; "
        f"scan cap = {N1_SCAN_MOTIFS_CAP} motifs, {N1_CANDIDATE_CAP:,} candidates, step={PWM_SCAN_STEP} bp.",
        "- Candidates: bedtools random windows outside exclusion; GC-matched 1:1 to bound positives.",
        "",
        "### N2 — accessible-but-unbound",
        "- ATAC peaks centered to 512 bp, excluding TF bound peaks (±1000 bp).",
        "- Ath primary: bulk ACR `Ath_GSE128434_ACRs.bed.gz` (`assay_source=bulk_GSE128434`).",
        "- Ath parallel: merged snATAC MACS3 peaks (`assay_source=snATAC_GSE332675`).",
        "- Cru: merged pseudobulk snATAC MACS3 peaks (`assay_source=snATAC_GSE332675`).",
        "",
        "### N3 — bound-at-ortholog (cross-species negative)",
        "- **Definition:** A bound peak in species A at (TF, ortholog gene) where species B has **no** bound peak "
        "at the same `(tf, ortholog_gene)` key.",
        "- Ath/Cru N3: orthogroup + `tf` keys from multiDAP peaks (legacy Brassicaceae5 annotation on peaks).",
        "- Breadth N3: **Ath-anchored RBH** gene mapping (`data/ref/orthology/rbh_ath_anchored/Ath_vs_{Sp}.tsv.gz`); "
        "Sp gene → Ath gene via RBH; compare bound status at same `tf`.",
        "- Ath N3 vs Cru: bound in Ath, ortholog unbound in Cru. Cru N3: bound in Cru, ortholog unbound in Ath.",
        "- Breadth: `{Sp}_N3_negatives.tsv.gz` = bound in Sp, Ath RBH ortholog unbound.",
        "",
        "### N2 — accessible-but-unbound (breadth)",
        "- Lu proximal ACRs (`data/processed/atac/lu/{Sp}_ACRs_proximal.tsv.gz`) for species with ATAC in TF panel.",
        "- Chrom naming must overlap assembly chrom.sizes (skip + document on mismatch).",
        "",
        "### Occlusion three-class",
        "- Labels: `background` | `unbound-motif` | `bound`.",
        "- Per species subsample up to 5,000 per class; background GC-matched to bound; unbound-motif from N1.",
        "",
        "## Tier sizes",
        "",
        "| tier | species | n |",
        "|------|---------|---|",
    ]
    for key, val in sorted(stats.get("counts", {}).items()):
        tier, sp = key.split(":", 1) if ":" in key else (key, "")
        lines.append(f"| {tier} | {sp} | {val:,} |")

    lines.extend(["", "## GC% distributions", ""])
    for key, gc in sorted(stats.get("gc", {}).items()):
        lines.extend(
            [
                f"### {key}",
                "",
                f"| stat | value |",
                f"|------|-------|",
                f"| n | {gc['n']:,} |",
                f"| mean | {gc['mean']:.4f} |",
                f"| median | {gc['median']:.4f} |",
                f"| stdev | {gc['stdev']:.4f} |",
                f"| min | {gc['min']:.4f} |",
                f"| max | {gc['max']:.4f} |",
                "",
            ]
        )

    if stats.get("occlusion"):
        lines.extend(["## Occlusion class counts", ""])
        for label, cnt in sorted(stats["occlusion"].items()):
            lines.append(f"- **{label}**: {cnt:,}")
        lines.append("")

    if stats.get("n2_skipped"):
        lines.extend(["## N2 skipped (breadth)", ""])
        for sp, reason in sorted(stats["n2_skipped"].items()):
            lines.append(f"- **{sp}**: {reason}")
        lines.append("")

    if stats.get("n3_rbh"):
        lines.extend(["## N3 RBH breadth", ""])
        lines.append("| species | status | n_out | rbh_gene_match_rate | notes |")
        lines.append("|---------|--------|------:|--------------------:|-------|")
        for sp, meta in sorted(stats["n3_rbh"].items()):
            if not isinstance(meta, dict):
                continue
            rate = meta.get("rbh_gene_match_rate", "")
            rate_s = f"{rate:.1%}" if isinstance(rate, float) else str(rate)
            notes = meta.get("reason", meta.get("report_only", ""))
            n_out = stats.get("counts", {}).get(f"N3:{sp}", "")
            lines.append(f"| {sp} | {meta.get('status', '')} | {n_out} | {rate_s} | {notes} |")
        lines.append("")

    lines.extend(["## N1 scanner metadata", "", "```json"])
    import json

    lines.append(json.dumps(stats.get("n1_meta", {}), indent=2))
    lines.append("```")
    lines.append("")

    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build N1/N2/N3 negatives and occlusion set")
    parser.add_argument("--bedtools", default=shutil.which("bedtools") or "bedtools")
    parser.add_argument("--species", nargs="+", default=["Ath", "Cru"])
    parser.add_argument("--skip-n1", action="store_true")
    parser.add_argument("--skip-n2", action="store_true")
    parser.add_argument("--skip-n3", action="store_true")
    parser.add_argument("--skip-occlusion", action="store_true")
    parser.add_argument(
        "--breadth-n3",
        action="store_true",
        help="Run Ath-anchored RBH N3 for breadth species (partner Ath)",
    )
    parser.add_argument(
        "--min-rbh-match-rate",
        type=float,
        default=MIN_RBH_GENE_MATCH_RATE,
        help="Skip breadth N3 when peak-gene RBH match rate is below this",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bedtools = args.bedtools
    if not bedtools or (not Path(bedtools).exists() and shutil.which(bedtools) is None):
        raise SystemExit("bedtools not found; module load bio/bedtools2")

    stats: Dict[str, object] = {"counts": {}, "gc": {}, "n1_meta": {}}

    log("Loading motifs...")
    motifs: List[Motif] = parse_jaspar_dir(JASPAR_DIR, MAX_JASPAR_MOTIFS)
  # PlantTFDB secondary (Ath)
    if PLANTTFDB_MEME.exists():
        motifs.extend(parse_meme_pwm(PLANTTFDB_MEME, "PlantTFDB", LICENSE["PlantTFDB"], MAX_PLANTTFDB_MOTIFS))
    write_motif_manifest(motifs)
    log(f"Loaded {len(motifs)} motifs")

    with tempfile.TemporaryDirectory(prefix="track_b_neg_") as tmpdir:
        tmp = Path(tmpdir)

        if not args.skip_n1:
            for sp in args.species:
                if sp not in SPECIES_CONFIG:
                    raise SystemExit(f"unknown species {sp!r}; configured: {sorted(SPECIES_CONFIG)}")
                sp_motifs = motifs if sp == "Ath" else [m for m in motifs if m.source == "JASPAR"]
                n, gc_vals, meta = build_n1(sp, bedtools, sp_motifs, tmp)
                stats["counts"][f"N1:{sp}"] = n
                stats["gc"][f"N1:{sp}"] = gc_stats(gc_vals)
                stats["n1_meta"][sp] = meta
                log(f"N1 {sp}: {n:,}")

        if not args.skip_n2:
            ath_sn = sorted(ATAC_DIR.glob(ATH_SNATAC_GLOB))
            cru_sn = sorted(ATAC_DIR.glob(CRU_SNATAC_GLOB))

            n2_targets: List[Tuple[str, Sequence[Path], str, Path, str]] = []
            if "Ath" in args.species:
                n2_targets.append(("Ath", [ATH_BULK_ATAC], "bulk_GSE128434", SPECIES_CONFIG["Ath"]["n2"], "bulk"))
                n2_targets.append(("Ath", ath_sn, "snATAC_GSE332675", SPECIES_CONFIG["Ath"]["n2_sn"], "sn"))
            if "Cru" in args.species:
                n2_targets.append(("Cru", cru_sn, "snATAC_GSE332675", SPECIES_CONFIG["Cru"]["n2"], "sn"))
            for sp in args.species:
                lu_bed = SPECIES_CONFIG.get(sp, {}).get("lu_atac") or LU_ATAC_PROXIMAL / f"{sp}_ACRs_proximal.tsv.gz"
                if sp in BREADTH_SPECIES and lu_bed.exists():
                    chrom_sizes = load_chrom_sizes(SPECIES_CONFIG[sp]["chrom_sizes"])
                    overlap_frac, n_atac_chr, n_overlap = atac_chrom_overlap(lu_bed, chrom_sizes)
                    if overlap_frac < 0.9:
                        log(
                            f"N2 {sp}: SKIP Lu ATAC — chrom overlap {overlap_frac:.1%} "
                            f"({n_overlap}/{n_atac_chr} atac chroms in assembly)"
                        )
                        stats.setdefault("n2_skipped", {})[sp] = (
                            f"chrom_mismatch overlap={overlap_frac:.3f}"
                        )
                        continue
                    n2_targets.append((sp, [lu_bed], "lu_proximal", SPECIES_CONFIG[sp]["n2"], "lu"))

            for sp, atac_paths, assay_source, out_path, tag in n2_targets:
                n, gc = build_n2_track(sp, atac_paths, assay_source, out_path, bedtools, tmp, tag)
                key = f"N2:{sp}" if tag != "sn" else f"N2:{sp}_snATAC"
                if tag == "lu":
                    key = f"N2:{sp}"
                stats["counts"][key] = n
                stats["gc"][key] = gc_stats(gc)
                log(f"N2 {sp} ({tag}): {n:,}")

        if not args.skip_n3:
            run_ath_cru = "Ath" in args.species or "Cru" in args.species
            if run_ath_cru and not args.breadth_n3:
                n, gc, meta = build_n3("Ath", "Cru", bedtools, tmp)
                stats["counts"]["N3:Ath"] = n
                stats["gc"]["N3:Ath"] = gc_stats(gc)
                stats["n1_meta"]["N3_Ath"] = meta
                log(f"N3 Ath (bound, Cru ortholog unbound): {n:,}")

                n, gc, meta = build_n3("Cru", "Ath", bedtools, tmp)
                stats["counts"]["N3:Cru"] = n
                stats["gc"]["N3:Cru"] = gc_stats(gc)
                stats["n1_meta"]["N3_Cru"] = meta
                log(f"N3 Cru (bound, Ath ortholog unbound): {n:,}")

            breadth_targets = [sp for sp in args.species if sp in BREADTH_SPECIES]
            if args.breadth_n3 or breadth_targets:
                stats.setdefault("n3_rbh", {})
                for sp in breadth_targets:
                    rbh_path = RBH_ATH_DIR / f"Ath_vs_{sp}.tsv.gz"
                    if not rbh_path.is_file():
                        log(f"N3 {sp}: SKIP — missing {rbh_path}")
                        stats["n3_rbh"][sp] = {"status": "SKIP", "reason": "missing_rbh_table"}
                        continue
                    sp_to_ath = load_rbh_sp_to_ath(sp)
                    peaks = read_peaks(SPECIES_CONFIG[sp]["peaks"])
                    match_rate = rbh_peak_gene_match_rate(sp, peaks, sp_to_ath)
                    if match_rate < args.min_rbh_match_rate:
                        log(
                            f"N3 {sp}: SKIP — RBH gene match rate {match_rate:.1%} "
                            f"< {args.min_rbh_match_rate:.1%}"
                        )
                        stats["n3_rbh"][sp] = {
                            "status": "SKIP",
                            "reason": "low_rbh_match_rate",
                            "rbh_gene_match_rate": match_rate,
                        }
                        continue

                    n, gc, meta = build_n3_rbh(sp, "Ath", bedtools, tmp)
                    stats["counts"][f"N3:{sp}"] = n
                    stats["gc"][f"N3:{sp}"] = gc_stats(gc)
                    meta["status"] = "OK"
                    stats["n3_rbh"][sp] = meta
                    log(
                        f"N3 {sp} (bound, Ath RBH ortholog unbound): {n:,} "
                        f"[RBH match {match_rate:.1%}]"
                    )

                    n_ath, gc_ath, meta_ath = build_n3_rbh(
                        "Ath",
                        sp,
                        bedtools,
                        tmp,
                        write_output=False,
                    )
                    stats["counts"][f"N3:Ath_vs_{sp}"] = n_ath
                    stats["gc"][f"N3:Ath_vs_{sp}"] = gc_stats(gc_ath)
                    stats["n3_rbh"][f"Ath_vs_{sp}"] = {**meta_ath, "status": "OK", "report_only": True}
                    log(
                        f"N3 Ath vs {sp} (bound, {sp} RBH ortholog unbound): {n_ath:,} "
                        f"[RBH match {meta_ath.get('rbh_gene_match_rate', 0):.1%}]"
                    )

        if not args.skip_occlusion:
            n_occ, occ_counts = build_occlusion(args.species, {}, bedtools, tmp)
            stats["counts"]["occlusion_total"] = n_occ
            stats["occlusion"] = occ_counts
            log(f"Occlusion three-class: {n_occ:,}")

    # bound GC reference
    for sp in args.species:
        if sp not in SPECIES_CONFIG:
            continue
        chrom_sizes = load_chrom_sizes(SPECIES_CONFIG[sp]["chrom_sizes"])
        peaks = read_peaks(SPECIES_CONFIG[sp]["peaks"])
        gcs = []
        with tempfile.TemporaryDirectory() as td:
            bed = Path(td) / "pos.bed"
            fa = Path(td) / "pos.fa"
            build_pos_bed(peaks, chrom_sizes, bed)
            run_cmd([bedtools, "getfasta", "-fi", str(SPECIES_CONFIG[sp]["assembly_fa"]), "-bed", str(bed), "-fo", str(fa)])
            gcs = [g for g, _ in gc_from_fasta(fa)]
        stats["gc"][f"bound:{sp}"] = gc_stats(gcs)
        stats["counts"][f"bound:{sp}"] = len(gcs)

    write_report(stats)
    log(f"Report: {REPORT_OUT}")


if __name__ == "__main__":
    main()
