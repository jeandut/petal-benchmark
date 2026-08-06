#!/usr/bin/env python3
"""§5.4 gbM conservation axis using Ath-anchored RBH orthology + Niederhuth Table S4."""
from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
from datetime import datetime
from pathlib import Path
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
RBH_WIDE = REPO / "data/ref/orthology/rbh_ath_anchored/rbh_wide.tsv.gz"
CROSSWALK_DIR = REPO / "data/ref/crosswalk"
CROSSWALK_SPECIES = ("Bdi", "Esa", "Sbi", "Bol")  # INCLUDE; Fve excluded (0% crosswalk)
OUT = REPO / "data/processed/methylation/gbm_conservation_rbh_ath.tsv.gz"
LOG = REPO / "data/logs/track_5_4_gbm_axis.md"
CONSERVATION_METHOD = "rbh_ath_anchored"

METHYL_PANEL = ("Ath", "Aly", "Bol", "Cru", "Esa", "Osa", "Ptr", "Sbi", "Fve", "Sly", "Bdi", "Gma")

GFF_PATHS = {
    "Aly": REPO / "data/ref/assemblies/Aly/Aly.gff3",
    "Bol": REPO / "data/ref/assemblies/Bol/Bol.gff3",
    "Cru": REPO / "data/ref/assemblies/Cru/Cru.gff3",
    "Esa": REPO / "data/ref/assemblies/Esa/Esa.gff3",
    "Osa": REPO / "data/ref/assemblies/Osa/Osa.gff3",
    "Ptr": REPO / "data/ref/assemblies/Ptr/Ptr.gff3",
    "Sbi": REPO / "data/ref/assemblies/Sbi/Sbi.gff3",
    "Fve": REPO / "data/ref/assemblies/Fve/Fve.gff3",
    "Sly": REPO / "data/ref/assemblies/Sly/Sly.gff3",
    "Bdi": REPO / "data/ref/annotations/Bdi/Bdi.gff3.gz",
    "Gma": REPO / "data/ref/annotations/Gma/Gma.gff3.gz",
}


def _import_track_helpers():
    sys.path.insert(0, str(REPO / "scripts"))
    from track_5_4_gbm_axis import (  # noqa: WPS433
        build_cru_id_map,
        is_gbm,
        load_table_s4,
    )

    return build_cru_id_map, is_gbm, load_table_s4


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


def normalize_gma_id(gene_id: str) -> str:
    return gene_id.replace("GLYMA_", "Glyma.").replace("_G", "G")


def normalize_sly_id(gene_id: str) -> str:
    return re.sub(r"\.\d+\.\d+$", "", gene_id)


def normalize_ptr_id(gene_id: str) -> str:
    return re.sub(r"\.v\d+\.\d+$", "", gene_id)


def build_aly_ancestor_map(gff_path: Path) -> Dict[str, str]:
    """GFF feature id -> Table S4 numeric ancestor root."""
    mapping: Dict[str, str] = {}
    with gff_path.open() as fh:
        for line in fh:
            if "\tgene\t" not in line and "\tmRNA\t" not in line:
                continue
            attrs = line.rstrip("\n").split("\t")[8]
            m_id = re.search(r"ID=([^;]+)", attrs)
            m_anc = re.search(r"ancestorIdentifier=([^;]+)", attrs)
            if not m_id or not m_anc:
                continue
            root = m_anc.group(1).split(".")[0]
            gid = m_id.group(1)
            mapping[gid] = root
            m_name = re.search(r"Name=([^;]+)", attrs)
            if m_name:
                mapping[m_name.group(1)] = root
    return mapping


def build_cru_pep_map(gff_path: Path, s4_ids: Set[str]) -> Dict[str, str]:
    """RBH pep / transcript ids -> Table S4 Carubv*m.g id."""
    gene_to_s4: Dict[str, str] = {}
    with gff_path.open() as fh:
        for line in fh:
            if "\tgene\t" not in line:
                continue
            attrs = line.rstrip("\n").split("\t")[8]
            m_id = re.search(r"ID=([^;]+)", attrs)
            m_anc = re.search(r"ancestorIdentifier=([^;]+)", attrs)
            if not m_id or not m_anc:
                continue
            anc = re.sub(r"\.v\d+\.\d+$", "", m_anc.group(1).strip())
            if anc in s4_ids:
                gene_to_s4[m_id.group(1)] = anc

    pep_map: Dict[str, str] = {}
    with gff_path.open() as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] not in ("mRNA", "CDS"):
                continue
            attrs = parts[8]
            m_id = re.search(r"ID=([^;]+)", attrs)
            m_par = re.search(r"Parent=([^;]+)", attrs)
            if not m_id or not m_par:
                continue
            parent = m_par.group(1)
            s4_id = gene_to_s4.get(parent)
            if not s4_id:
                m = re.match(r"(Carub\.\d+s\d+)\.\d+", m_id.group(1))
                if m:
                    s4_id = gene_to_s4.get(m.group(1) + ".v1.1")
            if not s4_id:
                continue
            pid = m_id.group(1)
            pep_map[pid] = s4_id
            pep_map[pid + ".p"] = s4_id
            pep_map[re.sub(r"\.p$", "", pid + ".p")] = s4_id
    return pep_map


def build_gff_token_index(gff_path: Path) -> Dict[str, Set[str]]:
    """token -> set of normalized lookup keys emitted from that feature."""
    index: Dict[str, Set[str]] = {}
    gz = str(gff_path).endswith(".gz")
    fh = gzip.open(gff_path, "rt") if gz else gff_path.open()
    with fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            if parts[2] not in ("gene", "mRNA", "transcript", "CDS"):
                continue
            attrs = parts[8]
            tokens: List[str] = []
            for key in ("ID", "Name", "locus_tag", "gene_id", "transcript_id", "protein_id"):
                m = re.search(rf"{key}=([^;]+)", attrs)
                if m:
                    v = (
                        m.group(1)
                        .replace("gene-", "")
                        .replace("gene:", "")
                        .replace("transcript:", "")
                        .replace("cds-", "")
                        .replace("rna-", "")
                    )
                    tokens.append(v)
            m = re.search(r"Dbxref=([^;]+)", attrs)
            if m:
                for tok in m.group(1).split(","):
                    tok = tok.strip()
                    if ":" in tok:
                        tok = tok.split(":", 1)[1]
                    tokens.append(tok)
            for tok in tokens:
                keys = {tok, strip_isoform(tok)}
                if tok not in index:
                    index[tok] = set()
                index[tok].update(keys)
    return index


def load_crosswalk_maps() -> Dict[str, Dict[str, str]]:
    """rbh_id -> s4_id for species with INCLUDE crosswalk (Bdi, Esa, Sbi, Bol)."""
    maps: Dict[str, Dict[str, str]] = {}
    for sp in CROSSWALK_SPECIES:
        path = CROSSWALK_DIR / f"{sp}_rbh_to_s4.tsv"
        if not path.is_file():
            continue
        m: Dict[str, str] = {}
        with path.open() as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                rbh_id = (row.get("rbh_id") or "").strip()
                s4_id = (row.get("s4_id") or "").strip()
                if rbh_id and s4_id:
                    m[rbh_id] = s4_id
        maps[sp] = m
    return maps


def load_rbh_wide(path: Path) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    rows: Dict[str, Dict[str, str]] = {}
    species_cols: List[str] = []
    with gzip.open(path, "rt", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"No header in {path}")
        species_cols = [c for c in reader.fieldnames if c != "ath_gene"]
        for row in reader:
            ath = (row.get("ath_gene") or "").strip()
            if not ath:
                continue
            ortho: Dict[str, str] = {}
            for sp in species_cols:
                val = (row.get(sp) or "").strip()
                if val:
                    ortho[sp] = val
            rows[ath] = ortho
    return rows, species_cols


class S4Resolver:
    def __init__(
        self,
        gene_classes: Dict[str, Dict[str, str]],
        build_cru_id_map_fn,
        crosswalk_maps: Optional[Dict[str, Dict[str, str]]] = None,
    ):
        self.gene_classes = gene_classes
        self.crosswalk_maps = crosswalk_maps or {}
        self.cru_map = build_cru_id_map_fn(REPO / "data/ref/assemblies/Cru/Cru.gff3")
        self.aly_map = build_aly_ancestor_map(GFF_PATHS["Aly"])
        cru_s4 = set(gene_classes.get("Cru", {}))
        self.cru_pep_map = build_cru_pep_map(GFF_PATHS["Cru"], cru_s4)
        self.gff_index = {
            sp: build_gff_token_index(path)
            for sp, path in GFF_PATHS.items()
            if path.is_file()
        }

    def resolve(self, species: str, ortholog_id: str) -> Optional[str]:
        gc = self.gene_classes.get(species, {})
        if not ortholog_id:
            return None

        candidates = [ortholog_id, strip_isoform(ortholog_id)]
        if species == "Gma":
            candidates.extend([normalize_gma_id(c) for c in list(candidates)])
        if species == "Sly":
            candidates.extend([normalize_sly_id(c) for c in list(candidates)])
        if species == "Ptr":
            candidates.extend([normalize_ptr_id(c) for c in list(candidates)])

        cw = self.crosswalk_maps.get(species, {})
        seen: Set[str] = set()
        for cand in candidates:
            if not cand or cand in seen:
                continue
            seen.add(cand)
            s4_id = cw.get(cand)
            if s4_id and s4_id in gc:
                return gc[s4_id]
            if cand in gc:
                return gc[cand]
            if species == "Cru":
                for key in (cand, cand + ".p"):
                    s4_id = self.cru_pep_map.get(key)
                    if s4_id and s4_id in gc:
                        return gc[s4_id]
                    mapped = self.cru_map.get(key)
                    if mapped and mapped.strip() in gc:
                        return gc[mapped.strip()]
            if species == "Aly":
                root = self.aly_map.get(cand)
                if root and root in gc:
                    return gc[root]

        idx = self.gff_index.get(species, {})
        for cand in candidates:
            for key in idx.get(cand, {cand}):
                if key in gc:
                    return gc[key]
        return None


def build_axis(
    gene_classes: Dict[str, Dict[str, str]],
    rbh: Dict[str, Dict[str, str]],
    resolver: S4Resolver,
    is_gbm_fn,
) -> Tuple[List[dict], dict]:
    ath_gc = gene_classes.get("Ath", {})
    rows: List[dict] = []
    panel_sizes: List[int] = []
    gbm_fracs: List[float] = []
    species_contrib: Counter = Counter()

    for ath_gene, ath_class in ath_gc.items():
        contributors: List[Tuple[str, str]] = [("Ath", ath_class)]
        n_absent = 0
        esa_class = ""

        ortho = rbh.get(ath_gene, {})
        for sp in METHYL_PANEL:
            if sp == "Ath":
                continue
            oid = ortho.get(sp, "")
            if not oid:
                n_absent += 1
                continue
            cls = resolver.resolve(sp, oid)
            if cls is None:
                continue
            contributors.append((sp, cls))
            if sp == "Esa":
                esa_class = cls

        panel_size = len(contributors)
        if panel_size == 0:
            continue
        for sp, _ in contributors:
            species_contrib[sp] += 1
        n_gbm = sum(1 for _, cls in contributors if is_gbm_fn(cls))
        gbm_frac = round(n_gbm / panel_size, 6)
        panel_sizes.append(panel_size)
        gbm_fracs.append(gbm_frac)

        rows.append(
            {
                "ath_gene": ath_gene,
                "panel_size": panel_size,
                "n_gbm": n_gbm,
                "gbm_frac": gbm_frac,
                "n_absent": n_absent,
                "conservation_method": CONSERVATION_METHOD,
                "esa_class": esa_class,
                "contributing_species": ",".join(sp for sp, _ in contributors),
            }
        )

    summary = {
        "n_rows": len(rows),
        "mean_panel_size": round(sum(panel_sizes) / len(panel_sizes), 4) if panel_sizes else 0.0,
        "mean_gbm_frac": round(sum(gbm_fracs) / len(gbm_fracs), 6) if gbm_fracs else 0.0,
        "min_panel_size": min(panel_sizes) if panel_sizes else 0,
        "max_panel_size": max(panel_sizes) if panel_sizes else 0,
        "n_panel_species": len(METHYL_PANEL),
        "species_contrib": species_contrib,
    }
    return rows, summary


def write_output(rows: List[dict]) -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ath_gene",
        "panel_size",
        "n_gbm",
        "gbm_frac",
        "n_absent",
        "conservation_method",
        "esa_class",
        "contributing_species",
    ]
    with gzip.open(OUT, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return OUT


def write_log(summary: dict, out_path: Path) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track §5.4 — gbM axis (Ath-anchored RBH)",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Method",
        "",
        f"- Orthology: `{RBH_WIDE.relative_to(REPO)}` (`conservation_method={CONSERVATION_METHOD}`)",
        f"- Methylation classes: Niederhuth Table S4 (`load_table_s4` from `track_5_4_gbm_axis.py`)",
        f"- Methyl panel ({len(METHYL_PANEL)} spp.): {', '.join(METHYL_PANEL)}",
        f"- RBH→S4 crosswalk (INCLUDE): {', '.join(CROSSWALK_SPECIES)} via `data/ref/crosswalk/{{Sp}}_rbh_to_s4.tsv`",
        "- Fve excluded from crosswalk (0% match); resolved via GFF only if possible",
        "- `panel_size` = species with both RBH ortholog and resolvable Table S4 class (includes Ath)",
        "- `n_absent` = panel species lacking an RBH ortholog for the Ath gene",
        "",
        "## Contributing species (sorted by frequency)",
        "",
    ]
    contrib = summary.get("species_contrib", Counter())
    for sp, cnt in contrib.most_common():
        lines.append(f"- **{sp}**: {cnt:,}")
    lines += [
        "",
        "## Results",
        "",
        f"| metric | value |",
        f"|--------|-------|",
        f"| rows | {summary['n_rows']:,} |",
        f"| mean panel_size | {summary['mean_panel_size']} |",
        f"| min / max panel_size | {summary['min_panel_size']} / {summary['max_panel_size']} |",
        f"| mean gbm_frac | {summary['mean_gbm_frac']} |",
        "",
        f"**Output:** `{out_path.relative_to(REPO)}`",
        "",
    ]
    LOG.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="§5.4 gbM axis via Ath-anchored RBH")
    parser.parse_args()

    if not RBH_WIDE.is_file():
        raise SystemExit(f"Missing RBH table: {RBH_WIDE}")

    build_cru_id_map, is_gbm_fn, load_table_s4 = _import_track_helpers()

    gene_classes, _ = load_table_s4()
    rbh, _ = load_rbh_wide(RBH_WIDE)
    crosswalk_maps = load_crosswalk_maps()
    resolver = S4Resolver(gene_classes, build_cru_id_map, crosswalk_maps)
    rows, summary = build_axis(gene_classes, rbh, resolver, is_gbm_fn)
    out_path = write_output(rows)
    write_log(summary, out_path)

    print(f"Wrote {out_path}")
    print(
        f"n_rows={summary['n_rows']} mean_panel_size={summary['mean_panel_size']} "
        f"mean_gbm_frac={summary['mean_gbm_frac']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
