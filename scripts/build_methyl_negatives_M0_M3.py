#!/usr/bin/env python3.9
"""Build Ath methylation gene-level negative tiers M0–M3 (gbM positives vs UM negatives)."""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
GENE_CLASSES = REPO / "data/processed/methylation/gene_classes"
OUT_DIR = REPO / "data/processed/methylation/negatives"
LOG_PATH = REPO / "data/logs/methyl_negatives_M0_M3.md"

ATH_GFF = REPO / "data/ref/assemblies/Ath/Ath.gff3"
ATH_FA = REPO / "data/ref/assemblies/Ath/Ath.fa"
ATH_ALLC = REPO / "data/processed/methylation/Ath_allc_sites.tsv.gz"
ATH_TE = REPO / "data/ref/assemblies/Ath/Ath.TE.bed"
RBH_WIDE = REPO / "data/ref/orthology/rbh_ath_anchored/rbh_wide.tsv.gz"

GFF_TO_ASM_CHROM = {
    "NC_003070.9": "Chr1",
    "NC_003071.7": "Chr2",
    "NC_003074.8": "Chr3",
    "NC_003075.7": "Chr4",
    "NC_003076.8": "Chr5",
}

M3_PARTNER_SPECIES = ("Aly", "Bol", "Osa", "Ptr", "Sly", "Gma", "Bdi", "Esa", "Sbi", "Cru")
MATCH_SEED = 42
EXPR_GLOBS = (
    "data/**/*tpm*",
    "data/**/*fpkm*",
    "data/**/*expression*",
    "data/**/*rna*seq*",
)


@dataclass
class GeneCovariates:
    gene_id: str
    chrom: str
    start: int
    end: int
    gene_length_bp: int
    exon_count: int
    cg_oe: float


def log(msg: str) -> None:
    print(msg, flush=True)


def normalize_ath_gene(gene_id: str) -> str:
    g = gene_id.strip().replace("gene-", "")
    return re.sub(r"\.\d+$", "", g)


def load_gene_ids(path: Path) -> List[str]:
    genes: List[str] = []
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        col = "gene_id" if reader.fieldnames and "gene_id" in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            gid = normalize_ath_gene(row.get(col, "") or "")
            if gid:
                genes.append(gid)
    return genes


def read_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    parts: List[str] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(parts).upper()
                name = line[1:].split()[0]
                parts = []
            elif line:
                parts.append(line)
        if name:
            seqs[name] = "".join(parts).upper()
    return seqs


def cg_oe_from_sequence(seq: str) -> float:
    seq = seq.upper()
    length = len(seq)
    if length < 2:
        return 0.0
    n_c = seq.count("C")
    n_g = seq.count("G")
    n_cg = sum(1 for i in range(length - 1) if seq[i] == "C" and seq[i + 1] == "G")
    expected = (n_c * n_g) / length if length else 0.0
    if expected <= 0:
        return 0.0
    return n_cg / expected


def parse_ath_covariates(gff_path: Path, fasta_path: Path) -> Dict[str, GeneCovariates]:
    exon_counts: Dict[str, int] = defaultdict(int)
    gene_coords: Dict[str, Tuple[str, int, int]] = {}

    with gff_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom = GFF_TO_ASM_CHROM.get(parts[0], parts[0])
            feature = parts[2]
            start, end = int(parts[3]), int(parts[4])
            attrs = parts[8]
            locus_m = re.search(r"locus_tag=([^;]+)", attrs)
            if not locus_m:
                continue
            gid = normalize_ath_gene(locus_m.group(1))
            if feature == "gene":
                gene_coords[gid] = (chrom, start, end)
            elif feature == "exon":
                exon_counts[gid] += 1

    fasta = read_fasta(fasta_path)
    covariates: Dict[str, GeneCovariates] = {}
    for gid, (chrom, start, end) in gene_coords.items():
        seq = fasta.get(chrom, "")[start - 1 : end]
        if not seq:
            continue
        length = end - start + 1
        exons = exon_counts.get(gid, 0)
        if exons == 0:
            exons = 1
        covariates[gid] = GeneCovariates(
            gene_id=gid,
            chrom=chrom,
            start=start,
            end=end,
            gene_length_bp=length,
            exon_count=exons,
            cg_oe=cg_oe_from_sequence(seq),
        )
    return covariates


def covariate_stats(genes: Sequence[str], cov: Dict[str, GeneCovariates]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for key, getter in (
        ("gene_length_bp", lambda g: float(cov[g].gene_length_bp)),
        ("exon_count", lambda g: float(cov[g].exon_count)),
        ("cg_oe", lambda g: cov[g].cg_oe),
    ):
        vals = [getter(g) for g in genes if g in cov]
        if not vals:
            out[key] = {"n": 0, "mean": 0.0, "stdev": 0.0}
        else:
            out[key] = {
                "n": len(vals),
                "mean": statistics.mean(vals),
                "stdev": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            }
    return out


def standardize(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    mean = statistics.mean(values.values())
    stdev = statistics.pstdev(values.values()) if len(values) > 1 else 1.0
    if stdev == 0:
        stdev = 1.0
    return {k: (v - mean) / stdev for k, v in values.items()}


def match_nearest_neighbor(
    positives: Sequence[str],
    negatives_pool: Sequence[str],
    cov: Dict[str, GeneCovariates],
    rng: random.Random,
) -> List[Tuple[str, str]]:
    pool = [g for g in negatives_pool if g in cov]
    pos = [g for g in positives if g in cov]
    if not pool or not pos:
        return []

    all_genes = list(set(pool) | set(pos))
    raw = {
        g: (
            float(cov[g].gene_length_bp),
            float(cov[g].exon_count),
            cov[g].cg_oe,
        )
        for g in all_genes
    }
    means = [statistics.mean(raw[g][i] for g in all_genes) for i in range(3)]
    stdevs = []
    for i in range(3):
        vals = [raw[g][i] for g in all_genes]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        stdevs.append(sd if sd > 0 else 1.0)

    def dist(a: str, b: str) -> float:
        return math.sqrt(
            sum(((raw[a][i] - raw[b][i]) / stdevs[i]) ** 2 for i in range(3))
        )

    order = pos[:]
    rng.shuffle(order)
    order.sort(key=lambda g: min(dist(g, u) for u in pool))

    used: Set[str] = set()
    pairs: List[Tuple[str, str]] = []
    for p in order:
        best_u = None
        best_d = float("inf")
        for u in pool:
            if u in used:
                continue
            d = dist(p, u)
            if d < best_d:
                best_d = d
                best_u = u
        if best_u is None:
            break
        used.add(best_u)
        pairs.append((p, best_u))
    return pairs


def find_expression_matrix() -> Optional[Path]:
    for pattern in EXPR_GLOBS:
        for path in REPO.glob(pattern):
            if not path.is_file():
                continue
            name = path.name.lower()
            if any(x in name for x in ("bigwig", "bw", "bwig", "allc", "peak", "motif")):
                continue
            if path.suffix in (".tsv", ".csv", ".txt", ".gz"):
                return path
    return None


def write_tier_tsv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def build_m3_rows(
    um_genes: Set[str],
    gbm_genes: Set[str],
    rng: random.Random,
) -> Tuple[List[dict], dict]:
    sys.path.insert(0, str(REPO / "scripts"))
    from build_gbm_axis_rbh import (  # noqa: WPS433
        S4Resolver,
        load_crosswalk_maps,
        load_rbh_wide,
    )
    from track_5_4_gbm_axis import build_cru_id_map, is_gbm, load_table_s4  # noqa: WPS433

    gene_classes, _ = load_table_s4()
    ath_classes = gene_classes.get("Ath", {})
    rbh, _ = load_rbh_wide(RBH_WIDE)
    resolver = S4Resolver(gene_classes, build_cru_id_map, load_crosswalk_maps())

    negatives: List[dict] = []
    partner_hits: Dict[str, int] = defaultdict(int)

    for ath_gene in sorted(um_genes):
        if ath_classes.get(ath_gene) != "UM":
            continue
        ortho = rbh.get(ath_gene, {})
        gbm_partners: List[Tuple[str, str, str]] = []
        for sp in M3_PARTNER_SPECIES:
            oid = ortho.get(sp, "")
            if not oid:
                continue
            cls = resolver.resolve(sp, oid)
            if cls and is_gbm(cls):
                gbm_partners.append((sp, oid, cls))
        if not gbm_partners:
            continue
        for sp, oid, cls in gbm_partners:
            partner_hits[sp] += 1
        sp0, oid0, cls0 = gbm_partners[0]
        negatives.append(
            {
                "gene_id": ath_gene,
                "label": "negative",
                "tier": "M3",
                "class": "UM",
                "matched_gene_id": "",
                "partner_species": sp0,
                "partner_gene": oid0,
                "partner_class": cls0,
                "partner_species_all": ",".join(sorted({p[0] for p in gbm_partners})),
            }
        )

    n_discordant = len(negatives)
    n_pair = min(n_discordant, len(gbm_genes))
    neg_sample = rng.sample(negatives, n_pair) if n_discordant > n_pair else negatives
    pos_ids = rng.sample(sorted(gbm_genes), n_pair)

    positives: List[dict] = []
    for gid in pos_ids:
        positives.append(
            {
                "gene_id": gid,
                "label": "positive",
                "tier": "M3",
                "class": "gbM",
                "matched_gene_id": "",
                "partner_species": "",
                "partner_gene": "",
                "partner_class": "",
                "partner_species_all": "",
            }
        )

    rows = positives + neg_sample
    meta = {
        "n_positive": len(positives),
        "n_negative": len(neg_sample),
        "n_negative_total_discordant": n_discordant,
        "ratio": round(len(positives) / len(neg_sample), 4) if neg_sample else 0.0,
        "partner_hits": dict(partner_hits),
    }
    return rows, meta


def tier_row(
    gene_id: str,
    label: str,
    tier: str,
    gene_class: str,
    matched: str,
    cov: Dict[str, GeneCovariates],
) -> dict:
    c = cov.get(gene_id)
    return {
        "gene_id": gene_id,
        "label": label,
        "tier": tier,
        "class": gene_class,
        "matched_gene_id": matched,
        "gene_length_bp": c.gene_length_bp if c else "",
        "exon_count": c.exon_count if c else "",
        "cg_oe": f"{c.cg_oe:.6f}" if c else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Ath methylation negative tiers M0–M3")
    parser.add_argument("--seed", type=int, default=MATCH_SEED)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    gbm_path = GENE_CLASSES / "Ath_gbM.tsv"
    um_path = GENE_CLASSES / "Ath_UM.tsv"
    if not gbm_path.is_file() or not um_path.is_file():
        log(f"Missing gene class files under {GENE_CLASSES}")
        return 1

    gbm_genes = load_gene_ids(gbm_path)
    um_genes = load_gene_ids(um_path)
    gbm_set = set(gbm_genes)
    um_set = set(um_genes)
    n_pos = len(gbm_genes)

    log("Computing Ath covariates from GFF + FASTA ...")
    cov = parse_ath_covariates(ATH_GFF, ATH_FA)
    gbm_cov = [g for g in gbm_genes if g in cov]
    um_cov = [g for g in um_genes if g in cov]
    n_pos = len(gbm_cov)
    log(f"  covariates for {len(cov):,} genes; gbM={n_pos:,} UM={len(um_cov):,}")

    expr_path = find_expression_matrix()
    m2_status = "M2 SKIPPED — no expression data"
    if expr_path:
        m2_status = f"M2 SKIPPED — found {expr_path.relative_to(REPO)} but no Ath gene TPM/FPKM matrix parser wired"

    # M0
    m0_um = rng.sample(um_cov, min(n_pos, len(um_cov)))
    m0_rows: List[dict] = []
    for gid in gbm_cov:
        m0_rows.append(tier_row(gid, "positive", "M0", "gbM", "", cov))
    for gid in m0_um:
        m0_rows.append(tier_row(gid, "negative", "M0", "UM", "", cov))

    # M1
    m1_pairs = match_nearest_neighbor(gbm_cov, um_cov, cov, rng)
    m1_neg_ids = [neg for _pos, neg in m1_pairs]
    m1_pos_ids = [pos for pos, _neg in m1_pairs]
    m1_before_neg = rng.sample(um_cov, min(len(m1_pos_ids), len(um_cov)))
    m1_rows: List[dict] = []
    for gid in m1_pos_ids:
        m1_rows.append(tier_row(gid, "positive", "M1", "gbM", "", cov))
    for pos, neg in m1_pairs:
        m1_rows.append(tier_row(neg, "negative", "M1", "UM", pos, cov))

    audit = {
        "M1_before": {
            "positive": covariate_stats(m1_pos_ids, cov),
            "negative": covariate_stats(m1_before_neg, cov),
        },
        "M1_after": {
            "positive": covariate_stats(m1_pos_ids, cov),
            "negative": covariate_stats(m1_neg_ids, cov),
        },
    }

    # M2
    m2_rows: List[dict] = []

    # M3
    m3_fieldnames = [
        "gene_id",
        "label",
        "tier",
        "class",
        "matched_gene_id",
        "partner_species",
        "partner_gene",
        "partner_class",
        "partner_species_all",
    ]
    m3_rows, m3_meta = build_m3_rows(um_set, gbm_set, rng)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    common_fields = [
        "gene_id",
        "label",
        "tier",
        "class",
        "matched_gene_id",
        "gene_length_bp",
        "exon_count",
        "cg_oe",
    ]
    n_m0 = write_tier_tsv(OUT_DIR / "Ath_M0.tsv.gz", m0_rows, common_fields)
    n_m1 = write_tier_tsv(OUT_DIR / "Ath_M1.tsv.gz", m1_rows, common_fields)
    n_m2 = write_tier_tsv(OUT_DIR / "Ath_M2.tsv.gz", m2_rows, common_fields) if m2_rows else 0
    n_m3 = write_tier_tsv(OUT_DIR / "Ath_M3.tsv.gz", m3_rows, m3_fieldnames)

    per_site_note = ""
    if ATH_ALLC.is_file():
        per_site_note = (
            "**Per-site methylation (deferred):** `Ath_allc_sites.tsv.gz` is available. "
            "Future tiers should match negatives on local CpG density (from allc) and "
            "TE overlap fraction (`Ath.TE.bed`) because teM is TE-driven; gene-level "
            "M1 covariates do not capture local CpG/TE context."
        )
    else:
        per_site_note = (
            "**Per-site methylation (deferred):** No Ath allc pipeline ready. "
            "When available, match on local CpG density + TE overlap (teM is TE-driven)."
        )

    lines = [
        "# Ath methylation gene-level negatives M0–M3",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Inputs",
        "",
        f"- Positives (gbM): `{gbm_path.relative_to(REPO)}` — {n_pos:,} genes",
        f"- UM pool: `{um_path.relative_to(REPO)}` — {len(um_genes):,} genes",
        f"- Covariates: Ath GFF + FASTA (gene length, exon count, CG O/E on gene body)",
        f"- RBH: `{RBH_WIDE.relative_to(REPO)}`",
        f"- M3 partners: {', '.join(M3_PARTNER_SPECIES)} (INCLUDE crosswalk: Bol, Esa, Sbi, Bdi)",
        "",
        "## Tier counts",
        "",
        "| tier | positives | negatives | ratio pos:neg | output |",
        "|------|-----------|-----------|---------------|--------|",
        f"| M0 | {len(gbm_cov):,} | {len(m0_um):,} | {len(gbm_cov)/max(len(m0_um),1):.3f} | `Ath_M0.tsv.gz` ({n_m0:,} rows) |",
        f"| M1 | {len(m1_pos_ids):,} | {len(m1_neg_ids):,} | {len(m1_pos_ids)/max(len(m1_neg_ids),1):.3f} | `Ath_M1.tsv.gz` ({n_m1:,} rows) |",
        f"| M2 | — | — | — | {m2_status} |",
        f"| M3 | {m3_meta['n_positive']:,} | {m3_meta['n_negative']:,} | {m3_meta['ratio']:.3f} | `Ath_M3.tsv.gz` ({n_m3:,} rows) |",
        "",
        "## M1 covariate matching audit",
        "",
        "Nearest-neighbor 1:1 matching on z-scored gene_length_bp, exon_count, cg_oe.",
        "",
        "| covariate | group | phase | mean | stdev |",
        "|-----------|-------|-------|------|-------|",
    ]
    for phase_key, phase_label in (("M1_before", "before match (random UM)"), ("M1_after", "after match")):
        for grp in ("positive", "negative"):
            for cov_name in ("gene_length_bp", "exon_count", "cg_oe"):
                st = audit[phase_key][grp][cov_name]
                lines.append(
                    f"| {cov_name} | {grp} | {phase_label} | {st['mean']:.4f} | {st['stdev']:.4f} |"
                )

    lines += [
        "",
        "## M2 expression",
        "",
        m2_status + (f" (checked: `{expr_path}`)" if expr_path else ""),
        "",
        "## M3 ortholog discordance",
        "",
        f"- Ath UM with ≥1 gbM RBH partner: **{m3_meta['n_negative_total_discordant']:,}** (sampled **{m3_meta['n_negative']:,}** for 1:1 tier)",
        f"- Paired Ath gbM positives: **{m3_meta['n_positive']:,}**",
        "",
        "### gbM partner species hits",
        "",
        "| species | n_M3_neg_with_partner |",
        "|---------|----------------------:|",
    ]
    for sp, cnt in sorted(m3_meta["partner_hits"].items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"| {sp} | {cnt:,} |")

    lines += [
        "",
        "## Per-site methylation note",
        "",
        per_site_note,
        "",
        f"**Seed:** {args.seed}",
        "",
    ]
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log(f"M0: {n_m0:,} rows → {OUT_DIR / 'Ath_M0.tsv.gz'}")
    log(f"M1: {n_m1:,} rows → {OUT_DIR / 'Ath_M1.tsv.gz'}")
    log(m2_status)
    log(f"M3: {n_m3:,} rows → {OUT_DIR / 'Ath_M3.tsv.gz'}")
    log(f"Log → {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
