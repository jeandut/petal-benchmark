#!/usr/bin/env python3
"""§4.3 ACR proximal conservation via Ath-anchored RBH + Lu et al. GSE128434 BEDs."""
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
RBH_WIDE = REPO / "data/ref/orthology/rbh_ath_anchored/rbh_wide.tsv.gz"
BED_DIR = REPO / "data/raw/GSE128434/BED"
OUT = REPO / "data/processed/atac/acr_conservation_rbh_ath.tsv.gz"
PROX_FRAC_OUT = REPO / "data/processed/atac/lu_proximal_fraction_by_species.tsv"
LOG = REPO / "data/logs/track_4_3_acr_conservation.md"
CONSERVATION_METHOD = "rbh_ath_anchored"
MAX_GENE_DIST_BP = 2000

BED_STEM_TO_CODE = {
    "Arabidopsis": "Ath",
    "Asparagus": "Aof",
    "Barley": "Hvu",
    "Brachypodium": "Bdi",
    "Eutrema": "Esa",
    "Maize": "Zma",
    "Phaseolus": "Pvu",
    "Populus": "Ptr",
    "Rice": "Osa",
    "Setaria": "Svi",
    "Sorghum": "Sbi",
    "Soybean": "Gma",
    "duckweed": "Spo",
}

GFF_PATHS = {
    "Ath": REPO / "data/ref/assemblies/Ath/Ath.gff3",
    "Osa": REPO / "data/ref/assemblies/Osa/Osa.gff3",
    "Ptr": REPO / "data/ref/assemblies/Ptr/Ptr.gff3",
    "Esa": REPO / "data/ref/assemblies/Esa/Esa.gff3",
    "Sbi": REPO / "data/ref/assemblies/Sbi/Sbi.gff3",
    "Bdi": REPO / "data/ref/annotations/Bdi/Bdi.gff3.gz",
    "Gma": REPO / "data/ref/annotations/Gma/Gma.gff3.gz",
    "Aof": REPO / "data/ref/annotations/Aof/Aof.gff3.gz",
    "Hvu": REPO / "data/ref/annotations/Hvu/Hvu.gff3.gz",
    "Pvu": REPO / "data/ref/annotations/Pvu/Pvu.gff3.gz",
    "Svi": REPO / "data/ref/annotations/Svi/Svi.gff3.gz",
    "Zma": REPO / "data/ref/annotations/Zma/Zma.gff3.gz",
    "Spo": REPO / "data/ref/annotations/Spo/Spo.gene.gff3.gz",
}

CHROM_SIZES = {
    "Sbi": REPO / "data/ref/assemblies/Sbi/Sbi.chrom.sizes",
}

ATH_BED_TO_GFF = {
    "chr1": "NC_003070.9",
    "chr2": "NC_003071.7",
    "chr3": "NC_003074.8",
    "chr4": "NC_003075.7",
    "chr5": "NC_003076.8",
}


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
class Acr:
    chrom: str
    start: int
    end: int
    label: str

    @property
    def mid(self) -> int:
        return (self.start + self.end) // 2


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


def normalize_rbh_gene_id(species: str, gene_id: str) -> Set[str]:
    """Return alias keys for matching GFF gene ids to RBH ortholog ids."""
    keys: Set[str] = set()
    g = gene_id.strip()
    if not g:
        return keys
    keys.add(g)
    keys.add(strip_isoform(g))
    if species == "Ath":
        keys.add(g.replace("gene-", ""))
        keys.add(strip_isoform(g.replace("gene-", "")))
    if species == "Cru":
        keys.add(re.sub(r"\.p$", "", g))
        m = re.match(r"(Carub\.\d+s\d+)", g)
        if m:
            keys.add(m.group(1))
    if species == "Gma":
        keys.add(g.replace("GLYMA_", "Glyma.").replace("_G", "G"))
    if species == "Sly":
        keys.add(re.sub(r"\.\d+\.\d+$", "", g))
    if species == "Ptr":
        keys.add(re.sub(r"\.v\d+\.\d+$", "", g))
    if species == "Bdi":
        keys.add(re.sub(r"v\d+$", "", g))
    return {k for k in keys if k}


def load_rbh_wide(path: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    with gzip.open(path, "rt", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        species_cols = [c for c in reader.fieldnames if c != "ath_gene"]
        for row in reader:
            ath = (row.get("ath_gene") or "").strip()
            if not ath:
                continue
            ortho = {}
            for sp in species_cols:
                val = (row.get(sp) or "").strip()
                if val:
                    ortho[sp] = val
            rows[ath] = ortho
    return rows


def load_esa_scaffold_map() -> Dict[str, str]:
    path = REPO / "data/ref/assemblies/Esa/scaffold_to_nw.tsv"
    mapping: Dict[str, str] = {}
    if not path.is_file():
        return mapping
    with path.open() as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                mapping[parts[0]] = parts[1]
    return mapping


def load_chr_index_map(chrom_sizes_path: Path) -> Dict[str, str]:
    """Map Lu-style Chr01 / chr1 labels to assembly contig names via ordered index."""
    ordered: List[str] = []
    with chrom_sizes_path.open() as fh:
        for line in fh:
            parts = line.strip().split()
            if parts:
                ordered.append(parts[0])
    main = [c for c in ordered if not c.startswith(("super_", "NW_", "scaffold_", "pseudo"))]
    mapping: Dict[str, str] = {}
    for i, contig in enumerate(main, start=1):
        for label in (
            str(i),
            f"chr{i}",
            f"Chr{i}",
            f"Chr{i:02d}",
            f"Chr_{i:02d}",
        ):
            mapping[label] = contig
    return mapping


def build_chrom_map(species: str, bed_chroms: Set[str], gff_chroms: Set[str]) -> Tuple[Dict[str, str], bool]:
    mapping: Dict[str, str] = {}
    if species == "Ath":
        for bc in bed_chroms:
            mapped = ATH_BED_TO_GFF.get(bc)
            if mapped:
                mapping[bc] = mapped
    elif species == "Esa":
        mapping.update(load_esa_scaffold_map())
    elif species == "Bdi":
        for bc in bed_chroms:
            m = re.match(r"Bd(\d+)", bc)
            if m:
                mapping[bc] = m.group(1)
    elif species == "Gma":
        for bc in bed_chroms:
            m = re.match(r"chr(\d+)$", bc, re.I)
            if m:
                mapping[bc] = str(int(m.group(1)))
    elif species == "Hvu":
        for bc in bed_chroms:
            m = re.match(r"chr(\d+H)$", bc, re.I)
            if m:
                mapping[bc] = m.group(1)
    elif species == "Aof":
        for bc in bed_chroms:
            m = re.match(r"AsparagusV1_(\d+)$", bc)
            if m:
                mapping[bc] = str(int(m.group(1)))
    elif species == "Pvu":
        for bc in bed_chroms:
            m = re.match(r"Chr(\d+)$", bc)
            if m:
                mapping[bc] = str(int(m.group(1)))
    elif species == "Svi":
        for bc in bed_chroms:
            m = re.match(r"Chr_(\d+)$", bc)
            if m:
                mapping[bc] = str(int(m.group(1)))
    elif species == "Zma":
        for bc in bed_chroms:
            if bc.isdigit():
                mapping[bc] = bc
    elif species == "Osa":
        for bc in bed_chroms:
            mapping[bc] = bc
    elif species == "Ptr":
        for bc in bed_chroms:
            mapping[bc] = bc

    cs_path = CHROM_SIZES.get(species)
    if cs_path and cs_path.is_file():
        idx_map = load_chr_index_map(cs_path)
        for bc in bed_chroms:
            if bc not in mapping and bc in idx_map:
                mapping[bc] = idx_map[bc]
            m = re.match(r"Chr0?(\d+)$", bc)
            if m and bc not in mapping:
                num = int(m.group(1))
                for key in (f"Chr{num:02d}", f"chr{num}", str(num)):
                    if key in idx_map:
                        mapping[bc] = idx_map[key]
                        break

    if not mapping:
        mapping = {bc: bc for bc in bed_chroms if bc in gff_chroms}

    mapped_targets = {mapping[bc] for bc in mapping}
    overlap = mapped_targets & gff_chroms
    usable = len(overlap) > 0 and len(overlap) >= max(1, len(bed_chroms) // 10)
    return mapping, usable


def parse_gff_genes(species: str, gff_path: Path) -> List[Gene]:
    genes: List[Gene] = []
    gz = str(gff_path).endswith(".gz")
    fh = gzip.open(gff_path, "rt") if gz else gff_path.open()
    with fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = parts[0]
            start, end = int(parts[3]), int(parts[4])
            attrs = parts[8]
            gene_id: Optional[str] = None
            m = re.search(r"locus_tag=([^;]+)", attrs)
            if m:
                gene_id = m.group(1)
            if not gene_id:
                m = re.search(r"ID=([^;]+)", attrs)
                if m:
                    gene_id = m.group(1).replace("gene-", "").replace("gene:", "")
            if not gene_id:
                m = re.search(r"Name=([^;]+)", attrs)
                if m:
                    gene_id = m.group(1)
            if gene_id:
                genes.append(Gene(chrom, start, end, gene_id))
    return genes


def genes_by_chrom(genes: Iterable[Gene]) -> Dict[str, List[Gene]]:
    by_chrom: Dict[str, List[Gene]] = defaultdict(list)
    for g in genes:
        by_chrom[g.chrom].append(g)
    for chrom in by_chrom:
        by_chrom[chrom].sort(key=lambda x: x.center)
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
            g = chrom_genes[j]
            if g.start <= pos <= g.end:
                return g
            d = min(abs(pos - g.start), abs(pos - g.end), abs(g.center - pos))
            if d < best_dist:
                best_dist = d
                best = g
    return best if best_dist <= max_dist else None


def load_lu_bed(path: Path) -> List[Acr]:
    acrs: List[Acr] = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#") or line.startswith("chrom"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            label = parts[4].strip().lower()
            acrs.append(Acr(parts[0], int(parts[1]), int(parts[2]), label))
    return acrs


def proximal_fraction(acrs: List[Acr]) -> Tuple[int, int, float]:
    total = len(acrs)
    prox = sum(1 for a in acrs if a.label in ("genic", "proximal"))
    frac = round(prox / total, 6) if total else 0.0
    return prox, total, frac


def genes_with_proximal_acr(
    species: str,
    acrs: List[Acr],
    genes_by_chr: Dict[str, List[Gene]],
    chrom_map: Dict[str, str],
) -> Tuple[Set[str], Set[str]]:
    prox_acrs = [a for a in acrs if a.label in ("genic", "proximal")]
    gene_keys: Set[str] = set()
    canonical: Set[str] = set()
    for acr in prox_acrs:
        gchrom = chrom_map.get(acr.chrom)
        if not gchrom:
            continue
        genes = genes_by_chr.get(gchrom, [])
        gene = nearest_gene(genes, acr.mid, MAX_GENE_DIST_BP)
        if not gene:
            continue
        gene_keys.update(normalize_rbh_gene_id(species, gene.gene_id))
        canonical.add(strip_isoform(gene.gene_id.replace("gene-", "")))
    return gene_keys, canonical


def ortholog_has_acr(ortholog_id: str, species: str, acr_gene_keys: Set[str]) -> bool:
    keys = normalize_rbh_gene_id(species, ortholog_id)
    return bool(keys & acr_gene_keys)


def find_bed_for_code(code: str) -> Optional[Path]:
    for stem, sp_code in BED_STEM_TO_CODE.items():
        if sp_code != code:
            continue
        matches = sorted(BED_DIR.glob(f"{stem}*_ACRs.bed.gz"))
        if matches:
            return matches[0]
    return None


def build_species_acr_sets() -> Tuple[Dict[str, Set[str]], Set[str], List[dict], List[str]]:
    acr_sets: Dict[str, Set[str]] = {}
    ath_genes_with_acr: Set[str] = set()
    prox_rows: List[dict] = []
    ungettable: List[str] = []

    for stem, code in BED_STEM_TO_CODE.items():
        bed_path = find_bed_for_code(code)
        gff_path = GFF_PATHS.get(code)
        if not bed_path or not bed_path.is_file():
            ungettable.append(f"{code} (missing BED)")
            continue
        if not gff_path or not gff_path.is_file():
            ungettable.append(f"{code} (missing GFF)")
            continue

        acrs = load_lu_bed(bed_path)
        prox, total, frac = proximal_fraction(acrs)
        prox_rows.append(
            {
                "species_code": code,
                "n_proximal_genic": prox,
                "n_total_acrs": total,
                "proximal_fraction": frac,
            }
        )

        bed_chroms = {a.chrom for a in acrs}
        genes = parse_gff_genes(code, gff_path)
        gff_chroms = {g.chrom for g in genes}
        chrom_map, usable = build_chrom_map(code, bed_chroms, gff_chroms)
        if not usable:
            ungettable.append(f"{code} (BED/GFF chrom mismatch)")
            continue

        by_chr = genes_by_chrom(genes)
        keys, canonical = genes_with_proximal_acr(code, acrs, by_chr, chrom_map)
        acr_sets[code] = keys
        if code == "Ath":
            ath_genes_with_acr = canonical

    return acr_sets, ath_genes_with_acr, prox_rows, ungettable


def build_conservation_axis(
    rbh: Dict[str, Dict[str, str]],
    acr_sets: Dict[str, Set[str]],
    ath_genes_with_acr: Set[str],
    lu_species: List[str],
) -> Tuple[List[dict], dict]:
    rows: List[dict] = []
    panel_sizes: List[int] = []
    acr_fracs: List[float] = []

    for ath_gene in sorted(ath_genes_with_acr):
        if not ath_gene.startswith("AT"):
            continue
        ortho = rbh.get(ath_gene, {})
        contributors: List[str] = ["Ath"]
        n_conserved = 1
        n_absent = 0

        for sp in lu_species:
            if sp == "Ath":
                continue
            oid = ortho.get(sp, "")
            if not oid:
                n_absent += 1
                continue
            contributors.append(sp)
            if ortholog_has_acr(oid, sp, acr_sets.get(sp, set())):
                n_conserved += 1

        panel_size = len(contributors)
        acr_frac = round(n_conserved / panel_size, 6) if panel_size else 0.0
        panel_sizes.append(panel_size)
        acr_fracs.append(acr_frac)
        rows.append(
            {
                "ath_gene": ath_gene,
                "panel_size": panel_size,
                "n_conserved": n_conserved,
                "acr_frac": acr_frac,
                "n_absent": n_absent,
                "conservation_method": CONSERVATION_METHOD,
                "contributing_species": ",".join(contributors),
            }
        )

    summary = {
        "n_rows": len(rows),
        "mean_panel_size": round(sum(panel_sizes) / len(panel_sizes), 4) if panel_sizes else 0.0,
        "mean_acr_frac": round(sum(acr_fracs) / len(acr_fracs), 6) if acr_fracs else 0.0,
        "min_panel_size": min(panel_sizes) if panel_sizes else 0,
        "max_panel_size": max(panel_sizes) if panel_sizes else 0,
        "n_ath_proximal_genes": len(ath_genes_with_acr),
    }
    return rows, summary


def write_output(rows: List[dict]) -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ath_gene",
        "panel_size",
        "n_conserved",
        "acr_frac",
        "n_absent",
        "conservation_method",
        "contributing_species",
    ]
    with gzip.open(OUT, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return OUT


def write_proximal_fraction(rows: List[dict]) -> Path:
    PROX_FRAC_OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["species_code", "n_proximal_genic", "n_total_acrs", "proximal_fraction"]
    with PROX_FRAC_OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return PROX_FRAC_OUT


def write_log(summary: dict, prox_rows: List[dict], ungettable: List[str], out_path: Path) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track §4.3 — ACR proximal conservation (Ath-anchored RBH)",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Method",
        "",
        f"- Lu ACR BEDs: `{BED_DIR.relative_to(REPO)}` (proximal + genic only; exclude distal)",
        f"- Orthology: `{RBH_WIDE.relative_to(REPO)}` (`conservation_method={CONSERVATION_METHOD}`)",
        "- Gene assignment: overlap with gene body (distance 0) or nearest gene ≤ 2 kb",
        "- `panel_size` = Ath + Lu species with RBH ortholog (absent RBH excluded)",
        "- `n_conserved` counts species whose RBH ortholog has ≥1 proximal/genic ACR (+ Ath by construction)",
        "",
        "## Results",
        "",
        f"| metric | value |",
        f"|--------|-------|",
        f"| Ath genes with proximal/genic ACR | {summary['n_ath_proximal_genes']:,} |",
        f"| conservation rows | {summary['n_rows']:,} |",
        f"| mean panel_size | {summary['mean_panel_size']} |",
        f"| min / max panel_size | {summary['min_panel_size']} / {summary['max_panel_size']} |",
        f"| mean acr_frac | {summary['mean_acr_frac']} |",
        "",
        "## Proximal fraction by species",
        "",
        "| species | n_proximal_genic | n_total | proximal_fraction |",
        "|---------|------------------|---------|-------------------|",
    ]
    for row in sorted(prox_rows, key=lambda r: r["species_code"]):
        lines.append(
            f"| {row['species_code']} | {row['n_proximal_genic']:,} | "
            f"{row['n_total_acrs']:,} | {row['proximal_fraction']:.4f} |"
        )
    if ungettable:
        lines += ["", "## Ungettable species (chrom / annotation mismatch)", ""]
        for item in ungettable:
            lines.append(f"- {item}")
    lines += ["", f"**Output:** `{out_path.relative_to(REPO)}`", ""]
    LOG.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="§4.3 ACR conservation via Ath-anchored RBH")
    parser.parse_args()

    if not RBH_WIDE.is_file():
        raise SystemExit(f"Missing RBH table: {RBH_WIDE}")

    rbh = load_rbh_wide(RBH_WIDE)
    acr_sets, ath_genes_with_acr, prox_rows, ungettable = build_species_acr_sets()
    lu_species = sorted({code for code in BED_STEM_TO_CODE.values() if code in acr_sets or code == "Ath"})
    if "Ath" not in acr_sets:
        raise SystemExit("Ath ACR/GFF processing failed — cannot build axis")

    rows, summary = build_conservation_axis(rbh, acr_sets, ath_genes_with_acr, lu_species)
    out_path = write_output(rows)
    write_proximal_fraction(prox_rows)
    write_log(summary, prox_rows, ungettable, out_path)

    print(f"Wrote {out_path}")
    print(
        f"n_rows={summary['n_rows']} mean_panel_size={summary['mean_panel_size']} "
        f"mean_acr_frac={summary['mean_acr_frac']} ungettable={ungettable}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
