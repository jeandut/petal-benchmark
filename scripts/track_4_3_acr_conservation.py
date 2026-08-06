#!/usr/bin/env python3
"""§4.3 ACR conservation via gene-proximity orthology projection (Brassicaceae5)."""
from __future__ import annotations

import argparse
import csv
import gzip
import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/processed/atac"
LOG = REPO / "data/logs/track_4_3_acr_conservation.md"
OG_PATH = (
    REPO
    / "data/ref/orthofinder/Brassicaceae5/Results_Brassicaceae5/Orthogroups/Orthogroups.tsv"
)

ATH_ACR = OUT / "Ath_GSE128434_ACRs.bed.gz"
CRU_PEAK_GLOB = "Cru_*_macs3_peaks.bed.gz"

BRASSICACEAE5 = ("Ath", "Cru", "Aly", "Bol", "Esa")
DEEP_CORE = ("Ath", "Cru")

ATH_NC_TO_CHR = {
    "NC_003070.9": "Chr1",
    "NC_003071.7": "Chr2",
    "NC_003074.8": "Chr3",
    "NC_003075.7": "Chr4",
    "NC_003076.8": "Chr5",
}

SPECIES_GFF = {
    "Ath": REPO / "data/ref/assemblies/Ath/Ath.gff3",
    "Cru": REPO / "data/ref/assemblies/Cru/Cru.gff3",
    "Aly": REPO / "data/ref/assemblies/Aly/Aly.gff3",
    "Bol": REPO / "data/ref/assemblies/Bol/Bol.gff3",
    "Esa": REPO / "data/ref/assemblies/Esa/Esa.gff3",
}

SPECIES_PEAKS = {
    "Ath": [ATH_ACR],
    "Cru": list(OUT.glob(CRU_PEAK_GLOB)),
    "Aly": list(OUT.glob("Aly_*_macs3_peaks.bed.gz")),
    "Bol": list(OUT.glob("Bol_*_macs3_peaks.bed.gz")),
    "Esa": list(OUT.glob("Esa_*_macs3_peaks.bed.gz")),
}

GENE_FLANK_BP = 2000
MAX_GENE_DIST_BP = 15_000


@dataclass(frozen=True)
class Gene:
    chrom: str
    start: int
    end: int
    gene_id: str

    @property
    def center(self) -> int:
        return (self.start + self.end) // 2


@dataclass(frozen=True)
class Interval:
    chrom: str
    start: int
    end: int


def normalize_og_gene(species: str, token: str) -> Optional[str]:
    token = token.strip()
    if not token:
        return None
    if species == "Ath":
        return re.sub(r"\.\d+$", "", token)
    if species == "Cru":
        token = re.sub(r"\.p$", "", token)
        return re.sub(r"\.\d+$", "", token)
    if species == "Esa":
        return re.sub(r"\.\d+$", "", token)
    if species in ("Aly", "Bol"):
        return re.sub(r"\.\d+$", "", token)
    return token


def cru_ancestor_to_table_id(ancestor: str) -> str:
    """Carubv10010485m.g.v1.0 -> Carubv10010485m.g"""
    return re.sub(r"\.v\d+\.\d+$", "", ancestor)


def parse_gff_genes(species: str, gff_path: Path) -> Tuple[List[Gene], Dict[str, str]]:
    """Return gene list and auxiliary ID aliases (OG/pep -> table gene id)."""
    genes: List[Gene] = []
    aliases: Dict[str, str] = {}
    chrom_map = ATH_NC_TO_CHR if species == "Ath" else {}

    with gff_path.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = chrom_map.get(parts[0], parts[0])
            start, end = int(parts[3]), int(parts[4])
            attrs = parts[8]

            gene_id: Optional[str] = None
            m = re.search(r"locus_tag=([^;]+)", attrs)
            if m:
                gene_id = m.group(1)
            if not gene_id:
                m = re.search(r"ID=([^;]+)", attrs)
                if m:
                    gene_id = m.group(1).replace("gene-", "")
            if not gene_id:
                continue

            genes.append(Gene(chrom, start, end, gene_id))
            aliases[gene_id] = gene_id

            if species == "Cru":
                m = re.search(r"ancestorIdentifier=([^;]+)", attrs)
                if m:
                    anc = cru_ancestor_to_table_id(m.group(1))
                    aliases[anc] = gene_id
                m = re.search(r"Name=([^;]+)", attrs)
                if m:
                    aliases[m.group(1)] = gene_id
            if species == "Esa":
                m = re.search(r"Name=([^;]+)", attrs)
                if m:
                    aliases[m.group(1)] = gene_id

    genes.sort(key=lambda g: (g.chrom, g.center))
    return genes, aliases


def genes_by_chrom(genes: Iterable[Gene]) -> Dict[str, List[Gene]]:
    by_chrom: Dict[str, List[Gene]] = defaultdict(list)
    for g in genes:
        by_chrom[g.chrom].append(g)
    for chrom in by_chrom:
        by_chrom[chrom].sort(key=lambda g: g.center)
    return by_chrom


def nearest_gene(chrom_genes: List[Gene], pos: int, max_dist: int) -> Optional[Gene]:
    if not chrom_genes:
        return None
    centers = [g.center for g in chrom_genes]
    i = bisect_left(centers, pos)
    best: Optional[Gene] = None
    best_dist = max_dist + 1
    for j in (i - 1, i):
        if 0 <= j < len(chrom_genes):
            d = abs(chrom_genes[j].center - pos)
            if d < best_dist:
                best_dist = d
                best = chrom_genes[j]
    return best if best_dist <= max_dist else None


def load_orthogroups() -> Tuple[Dict[str, Dict[str, str]], Dict[str, Set[str]]]:
    """gene_id -> og_id per species; og_id -> {species: {gene_ids}}."""
    gene_to_og: Dict[str, Dict[str, str]] = {sp: {} for sp in BRASSICACEAE5}
    og_genes: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))

    with OG_PATH.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            og = row["Orthogroup"]
            for sp in BRASSICACEAE5:
                raw = row.get(sp, "") or ""
                for token in raw.split(","):
                    gid = normalize_og_gene(sp, token)
                    if not gid:
                        continue
                    gene_to_og[sp][gid] = og
                    og_genes[og][sp].add(gid)
    return gene_to_og, og_genes


def resolve_gene_id(species: str, token: str, aliases: Dict[str, str]) -> Optional[str]:
    gid = normalize_og_gene(species, token)
    if not gid:
        return None
    return aliases.get(gid, gid)


def load_peaks(paths: List[Path]) -> Dict[str, List[Interval]]:
    by_chrom: Dict[str, List[Interval]] = defaultdict(list)
    for path in paths:
        if not path.is_file():
            continue
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                if not line.strip() or line.startswith("chrom"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                chrom, start, end = parts[0], int(parts[1]), int(parts[2])
                by_chrom[chrom].append(Interval(chrom, start, end))
    for chrom in by_chrom:
        by_chrom[chrom].sort(key=lambda x: x.start)
    return by_chrom


def intervals_overlap(a: Interval, b_start: int, b_end: int) -> bool:
    return a.start < b_end and b_start < a.end


def has_peak_near_gene(
    peaks_by_chrom: Dict[str, List[Interval]],
    gene: Gene,
    flank: int,
) -> bool:
    win_start = max(0, gene.start - flank)
    win_end = gene.end + flank
    peaks = peaks_by_chrom.get(gene.chrom, [])
    for pk in peaks:
        if pk.end < win_start:
            continue
        if pk.start > win_end:
            break
        if intervals_overlap(pk, win_start, win_end):
            return True
    return False


def merge_cru_peaks(out_path: Path) -> int:
    """Write merged Cru peak BED for reuse."""
    paths = sorted(OUT.glob(CRU_PEAK_GLOB))
    rows: List[Tuple[str, int, int]] = []
    for path in paths:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                if not line.strip():
                    continue
                c, s, e = line.split("\t")[:3]
                rows.append((c, int(s), int(e)))
    rows.sort()
    merged: List[Tuple[str, int, int]] = []
    for c, s, e in rows:
        if merged and merged[-1][0] == c and s <= merged[-1][2]:
            merged[-1] = (c, merged[-1][1], max(merged[-1][2], e))
        else:
            merged.append((c, s, e))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as fh:
        for c, s, e in merged:
            fh.write(f"{c}\t{s}\t{e}\n")
    return len(merged)


def run_conservation(flank: int, max_gene_dist: int) -> dict:
    if not ATH_ACR.is_file():
        raise SystemExit(f"Missing Ath ACR bed: {ATH_ACR}")
    if not OG_PATH.is_file():
        raise SystemExit(f"Missing Orthogroups: {OG_PATH}")

    cru_merged = OUT / "Cru_merged_macs3_peaks.bed.gz"
    n_cru = merge_cru_peaks(cru_merged)
    SPECIES_PEAKS["Cru"] = [cru_merged]

    gene_to_og, og_genes = load_orthogroups()
    species_genes: Dict[str, Dict[str, List[Gene]]] = {}
    species_aliases: Dict[str, Dict[str, str]] = {}
    species_peaks: Dict[str, Dict[str, List[Interval]]] = {}

    for sp in BRASSICACEAE5:
        gff = SPECIES_GFF[sp]
        if not gff.is_file():
            continue
        genes, aliases = parse_gff_genes(sp, gff)
        species_genes[sp] = genes_by_chrom(genes)
        species_aliases[sp] = aliases
        peak_paths = SPECIES_PEAKS.get(sp, [])
        if sp == "Ath":
            peak_paths = [ATH_ACR]
        species_peaks[sp] = load_peaks(peak_paths)

    # Per Ath ACR -> gene -> OG -> conservation across panel
    acr_assignments: List[dict] = []
    og_panel_hits: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    og_query_acrs: Dict[str, int] = defaultdict(int)

    with gzip.open(ATH_ACR, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("chrom"):
                continue
            parts = line.rstrip("\n").split("\t")
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            mid = (start + end) // 2
            acr_id = f"{chrom}:{start}-{end}"

            gene = nearest_gene(species_genes.get("Ath", {}).get(chrom, []), mid, max_gene_dist)
            if not gene:
                continue
            og = gene_to_og["Ath"].get(gene.gene_id)
            if not og:
                continue

            og_query_acrs[og] += 1
            row = {
                "acr_id": acr_id,
                "query_species": "Ath",
                "chrom": chrom,
                "start": start,
                "end": end,
                "nearest_gene": gene.gene_id,
                "og_id": og,
            }
            acr_assignments.append(row)

            for panel_name, panel in (
                ("deep_core", DEEP_CORE),
                ("brassicaceae5", BRASSICACEAE5),
            ):
                for sp in panel:
                    if sp not in species_genes:
                        continue
                    ortho_ids = og_genes[og].get(sp, set())
                    if not ortho_ids:
                        continue
                    for oid in ortho_ids:
                        gid = resolve_gene_id(sp, oid, species_aliases.get(sp, {}))
                        if not gid:
                            continue
                        # locate gene coords
                        found = None
                        for gl in species_genes[sp].values():
                            for g in gl:
                                if g.gene_id == gid:
                                    found = g
                                    break
                            if found:
                                break
                        if not found:
                            continue
                        if has_peak_near_gene(species_peaks.get(sp, {}), found, flank):
                            og_panel_hits[og][panel_name].add(sp)
                            break

    # OG-level summary rows
    summary_rows: List[dict] = []
    for og, n_acrs in sorted(og_query_acrs.items()):
        for panel_name, panel in (
            ("deep_core", DEEP_CORE),
            ("brassicaceae5", BRASSICACEAE5),
        ):
            available = [sp for sp in panel if sp in species_genes and og_genes[og].get(sp)]
            panel_size = len(available)
            if panel_size == 0:
                continue
            n_with = len(og_panel_hits[og].get(panel_name, set()) & set(available))
            summary_rows.append(
                {
                    "og_id": og,
                    "panel": panel_name,
                    "panel_size": panel_size,
                    "n_species_with_acr": n_with,
                    "conserved_frac": round(n_with / panel_size, 6),
                    "n_ath_query_acrs": n_acrs,
                }
            )

    out_path = OUT / "acr_conservation.tsv.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "record_type",
        "og_id",
        "panel",
        "panel_size",
        "n_species_with_acr",
        "conserved_frac",
        "n_ath_query_acrs",
        "acr_id",
        "query_species",
        "chrom",
        "start",
        "end",
        "nearest_gene",
    ]
    with gzip.open(out_path, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in summary_rows:
            out = {"record_type": "og_summary", **row}
            for k in fieldnames:
                out.setdefault(k, "")
            writer.writerow(out)
        for row in acr_assignments[:50000]:  # cap detail rows for file size
            out = {
                "record_type": "acr_detail",
                "og_id": row["og_id"],
                "acr_id": row["acr_id"],
                "query_species": row["query_species"],
                "chrom": row["chrom"],
                "start": row["start"],
                "end": row["end"],
                "nearest_gene": row["nearest_gene"],
            }
            for k in fieldnames:
                out.setdefault(k, "")
            writer.writerow(out)

    deep_fracs = [r["conserved_frac"] for r in summary_rows if r["panel"] == "deep_core"]
    b5_fracs = [r["conserved_frac"] for r in summary_rows if r["panel"] == "brassicaceae5"]

    stats = {
        "n_ath_acrs": sum(1 for _ in gzip.open(ATH_ACR, "rt")),
        "n_assigned_acrs": len(acr_assignments),
        "n_ogs_with_acrs": len(og_query_acrs),
        "n_cru_merged_peaks": n_cru,
        "deep_core_mean_frac": round(sum(deep_fracs) / len(deep_fracs), 4) if deep_fracs else 0.0,
        "deep_core_median_frac": round(sorted(deep_fracs)[len(deep_fracs) // 2], 4) if deep_fracs else 0.0,
        "b5_mean_frac": round(sum(b5_fracs) / len(b5_fracs), 4) if b5_fracs else 0.0,
        "out_path": str(out_path.relative_to(REPO)),
    }
    return stats


def write_log(stats: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track §4.3 — ACR conservation",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Method",
        "",
        "- Query: Ath GSE128434 ACRs (`Ath_GSE128434_ACRs.bed.gz`)",
        "- Target peaks: merged Cru MACS3 (`Cru_merged_macs3_peaks.bed.gz`) + optional Aly/Bol/Esa",
        "- Gene assignment: nearest GFF gene within "
        f"{MAX_GENE_DIST_BP:,} bp; orthology via Brassicaceae5 Orthogroups",
        f"- Conservation window: gene body ± {GENE_FLANK_BP:,} bp peak overlap",
        "",
        "## Counts",
        "",
        f"| metric | value |",
        f"|--------|-------|",
        f"| Ath ACRs (input) | {stats['n_ath_acrs']:,} |",
        f"| ACRs assigned to gene+OG | {stats['n_assigned_acrs']:,} |",
        f"| OGs with ≥1 Ath ACR | {stats['n_ogs_with_acrs']:,} |",
        f"| Cru merged peaks | {stats['n_cru_merged_peaks']:,} |",
        f"| deep_core mean conserved_frac | {stats['deep_core_mean_frac']} |",
        f"| deep_core median conserved_frac | {stats['deep_core_median_frac']} |",
        f"| brassicaceae5 mean conserved_frac | {stats['b5_mean_frac']} |",
        "",
        f"**Output:** `{stats['out_path']}`",
        "",
    ]
    LOG.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="§4.3 ACR conservation axis")
    parser.add_argument("--flank", type=int, default=GENE_FLANK_BP)
    parser.add_argument("--max-gene-dist", type=int, default=MAX_GENE_DIST_BP)
    args = parser.parse_args()

    stats = run_conservation(args.flank, args.max_gene_dist)
    write_log(stats)
    print(f"Wrote {OUT / 'acr_conservation.tsv.gz'}")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
