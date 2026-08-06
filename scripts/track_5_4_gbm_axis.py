#!/usr/bin/env python3
"""§5.4 gbM axis from Niederhuth Table S4 (34-species panel) + Brassicaceae5 orthology."""
from __future__ import annotations

import argparse
import csv
import gzip
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
RAW_NIED = REPO / "data/raw/Niederhuth"
OUT = REPO / "data/processed/methylation"
LOG = REPO / "data/logs/track_5_4_gbm_axis.md"
OG_PATH = (
    REPO
    / "data/ref/orthofinder/Brassicaceae5/Results_Brassicaceae5/Orthogroups/Orthogroups.tsv"
)

PART_A = RAW_NIED / "TableS4_partA_Ath_to_Ljaponicus.xlsx"
PART_B = RAW_NIED / "TableS4_partB_Mdomestica_to_Zmays.xlsx"

GBM_CLASS = "CG-gbm"
BRASSICACEAE5 = ("Ath", "Cru", "Aly", "Bol", "Esa")

# Niederhuth sheet name -> species code (34-species panel)
SHEET_TO_CODE = {
    "A. lyrata": "Aly",
    "A. thaliana": "Ath",
    "A. trichopoda": "Atr",
    "B. distachyon": "Bdi",
    "B. oleracea": "Bol",
    "B. rapa": "Bra",
    "B. vulgaris": "Bvu",
    "C. clementina": "Ccl",
    "C. rubella": "Cru",
    "C. sativa": "Csa",
    "C. sativus": "Csv",
    "E. grandis": "Egr",
    "E. salsugineum": "Esa",
    "F. vesca": "Fve",
    "G. max": "Gma",
    "G. raimondii": "Gra",
    "L. japonicus": "Lja",
    "M. domestica": "Mdo",
    "M. esculenta": "Mes",
    "M. guttatus": "Mgu",
    "M .truncatula": "Mtr",
    "O. sativa": "Osa",
    "P. hallii": "Pha",
    "P. persica": "Ppe",
    "P. trichocarpa": "Ptr",
    "P. virgatum": "Pvi",
    "P. vulgaris": "Pvu",
    "R. communis": "Rco",
    "S. bicolor": "Sbi",
    "S. lycopersicum": "Sly",
    "S. viridis": "Svi",
    "T. cacao": "Tca",
    "V. vinifera": "Vvi",
    "Z. mays": "Zma",
}

PANEL_34 = tuple(SHEET_TO_CODE[c] for c in sorted(SHEET_TO_CODE, key=lambda x: SHEET_TO_CODE[x]))


def _xlsx_sheet_path(z: zipfile.ZipFile, sheet_name: str) -> Tuple[str, List[str]]:
    ss: List[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si"):
            text = "".join(
                n.text or ""
                for n in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
            )
            ss.append(text)
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rid2target = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
    for sheet in wb.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet"):
        if sheet.attrib.get("name") != sheet_name:
            continue
        rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = rid2target[rid]
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        return target, ss
    raise KeyError(f"sheet not found: {sheet_name}")


def _row_values(row, ss: List[str]) -> List[str]:
    vals: List[str] = []
    for cell in row.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
        v = cell.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
        if v is None:
            continue
        if cell.attrib.get("t") == "s":
            vals.append(ss[int(v.text)])
        else:
            vals.append(v.text or "")
    return vals


def load_table_s4() -> Tuple[Dict[str, Dict[str, str]], Dict[str, Counter]]:
    """species_code -> {gene_id -> class}; species_code -> class counts."""
    cache = OUT / "niederhuth_table_s4_cache.tsv.gz"
    gene_classes: Dict[str, Dict[str, str]] = {}
    class_counts: Dict[str, Counter] = {}

    if cache.is_file():
        import gzip as _gzip

        with _gzip.open(cache, "rt") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                code, gene, cls = row["species_code"], row["gene_id"], row["class"]
                gene_classes.setdefault(code, {})[gene] = cls
        for code, gc in gene_classes.items():
            class_counts[code] = Counter(gc.values())
        return gene_classes, class_counts

    try:
        import openpyxl
    except ImportError:
        openpyxl = None  # type: ignore

    cache_rows: List[dict] = []

    for xlsx in (PART_A, PART_B):
        if not xlsx.is_file():
            continue
        if openpyxl:
            wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
            for sheet_name in wb.sheetnames:
                code = SHEET_TO_CODE.get(sheet_name)
                if not code:
                    continue
                ws = wb[sheet_name]
                gc: Dict[str, str] = {}
                cc: Counter = Counter()
                for i, row in enumerate(ws.iter_rows(values_only=True)):
                    if i == 0 or not row or len(row) < 2:
                        continue
                    gene, cls = str(row[0]), str(row[1])
                    gc[gene] = cls
                    cc[cls] += 1
                    cache_rows.append({"species_code": code, "gene_id": gene, "class": cls})
                gene_classes[code] = gc
                class_counts[code] = cc
            wb.close()
        else:
            with zipfile.ZipFile(xlsx) as z:
                wb = ET.fromstring(z.read("xl/workbook.xml"))
                sheets = [
                    s.attrib.get("name")
                    for s in wb.findall(
                        ".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet"
                    )
                ]
                for sheet_name in sheets:
                    code = SHEET_TO_CODE.get(sheet_name)
                    if not code:
                        continue
                    target, ss = _xlsx_sheet_path(z, sheet_name)
                    sh = ET.fromstring(z.read(target))
                    rows = sh.findall(
                        ".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"
                    )
                    gc = {}
                    cc = Counter()
                    for row in rows[1:]:
                        vals = _row_values(row, ss)
                        if len(vals) < 2:
                            continue
                        gene, cls = vals[0], vals[1]
                        gc[gene] = cls
                        cc[cls] += 1
                        cache_rows.append({"species_code": code, "gene_id": gene, "class": cls})
                    gene_classes[code] = gc
                    class_counts[code] = cc

    if cache_rows:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, "wt", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["species_code", "gene_id", "class"], delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(cache_rows)

    return gene_classes, class_counts


def normalize_og_gene(species: str, token: str) -> Optional[str]:
    token = token.strip()
    if not token:
        return None
    if species == "Ath":
        return re.sub(r"\.\d+$", "", token)
    if species == "Cru":
        token = re.sub(r"\.p$", "", token)
        return re.sub(r"\.\d+$", "", token)
    return re.sub(r"\.\d+$", "", token)


def cru_pep_to_table_id(pep_id: str) -> str:
    """Best-effort: Carub.0005s1781.1.p -> Carubv* via stripping; OG uses pep IDs."""
    base = re.sub(r"\.p$", "", pep_id)
    base = re.sub(r"\.\d+$", "", base)
    return base


def load_orthogroups() -> Tuple[Dict[str, Dict[str, Set[str]]], Dict[str, Dict[str, str]]]:
    """og_id -> {species: gene_ids}; species -> {gene_id: og_id}."""
    og_genes: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    gene_to_og: Dict[str, Dict[str, str]] = {sp: {} for sp in BRASSICACEAE5}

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
                    og_genes[og][sp].add(gid)
                    gene_to_og[sp][gid] = og
    return og_genes, gene_to_og


def is_gbm(cls: Optional[str]) -> bool:
    return cls == GBM_CLASS


def build_cru_id_map(gff_path: Path) -> Dict[str, str]:
    """Map Cru pep/OG ids (Carub.*) to Table S4 ids (Carubv*m.g)."""
    mapping: Dict[str, str] = {}
    with gff_path.open() as fh:
        for line in fh:
            if "\tgene\t" not in line:
                continue
            m_id = re.search(r"ID=([^;]+)", line)
            m_anc = re.search(r"ancestorIdentifier=([^;]+)", line)
            if not m_id:
                continue
            gid = m_id.group(1)
            if m_anc:
                anc = re.sub(r"\.v\d+\.\d+$", "", m_anc.group(1))
                mapping[gid] = anc
                base = re.sub(r"\.\d+$", "", gid)
                mapping[base] = anc
    return mapping


def build_gbm_axis(
    gene_classes: Dict[str, Dict[str, str]],
    include_ath_genes: bool = True,
) -> Tuple[List[dict], dict]:
    og_genes, gene_to_og = load_orthogroups()
    cru_map = build_cru_id_map(REPO / "data/ref/assemblies/Cru/Cru.gff3")
    rows: List[dict] = []

    def resolve_class(sp: str, gid: str) -> Optional[str]:
        cls = gene_classes.get(sp, {}).get(gid)
        if cls is not None:
            return cls
        if sp == "Cru":
            mapped = cru_map.get(gid)
            if mapped:
                return gene_classes.get("Cru", {}).get(mapped)
        return None

    # Per-OG rows using Brassicaceae5 orthology + Table S4 for those species
    for og, sp_genes in sorted(og_genes.items()):
        for panel_name, panel in (
            ("brassicaceae5", BRASSICACEAE5),
            ("deep_core", ("Ath", "Cru")),
        ):
            present: List[Tuple[str, str, str]] = []  # species, gene_id, class
            for sp in panel:
                ids = sp_genes.get(sp, set())
                if not ids:
                    continue
                for gid in ids:
                    cls = resolve_class(sp, gid)
                    if cls is not None:
                        present.append((sp, gid, cls))
                        break
            panel_size = len(present)
            if panel_size == 0:
                continue
            n_gbm = sum(1 for _, _, c in present if is_gbm(c))
            esa_status = ""
            for sp, _, cls in present:
                if sp == "Esa":
                    esa_status = "gbM_loss_control"
            rows.append(
                {
                    "record_type": "og_summary",
                    "og_id": og,
                    "ath_gene": "",
                    "panel": panel_name,
                    "panel_size": panel_size,
                    "n_gbm": n_gbm,
                    "gbm_frac": round(n_gbm / panel_size, 6),
                    "esa_status": esa_status,
                }
            )

    # Per Ath gene (anchor) with B5 orthologs in Table S4
    if include_ath_genes:
        ath_gc = gene_classes.get("Ath", {})
        for ath_gene in gene_to_og["Ath"]:
            if ath_gene not in ath_gc:
                continue
            og = gene_to_og["Ath"][ath_gene]
            panel_hits: List[Tuple[str, str]] = []
            for sp in BRASSICACEAE5:
                for gid in og_genes[og].get(sp, set()):
                    cls = resolve_class(sp, gid)
                    if cls is not None:
                        panel_hits.append((sp, cls))
                        break
            panel_size = len(panel_hits)
            n_gbm = sum(1 for _, c in panel_hits if is_gbm(c))
            rows.append(
                {
                    "record_type": "ath_gene",
                    "og_id": og,
                    "ath_gene": ath_gene,
                    "panel": "brassicaceae5_table_s4",
                    "panel_size": panel_size,
                    "n_gbm": n_gbm,
                    "gbm_frac": round(n_gbm / panel_size, 6) if panel_size else 0.0,
                    "esa_status": "gbM_loss_control" if any(sp == "Esa" for sp, _ in panel_hits) else "",
                }
            )

    # Species-level gbM prevalence (34-species panel)
    species_stats = {}
    for code in PANEL_34:
        cc = Counter()
        gc = gene_classes.get(code, {})
        for cls in gc.values():
            cc[cls] += 1
        n_genes = sum(cc.values())
        n_gbm = cc.get(GBM_CLASS, 0)
        species_stats[code] = {
            "n_genes": n_genes,
            "n_gbm": n_gbm,
            "gbm_prevalence": round(n_gbm / n_genes, 6) if n_genes else 0.0,
            "class_counts": dict(cc),
        }

    esa = species_stats.get("Esa", {})
    summary = {
        "n_panel_species": len([c for c in PANEL_34 if c in gene_classes]),
        "n_og_rows": sum(1 for r in rows if r["record_type"] == "og_summary"),
        "n_ath_gene_rows": sum(1 for r in rows if r["record_type"] == "ath_gene"),
        "esa_n_gbm": esa.get("n_gbm", 0),
        "esa_n_genes": esa.get("n_genes", 0),
        "esa_gbm_prevalence": esa.get("gbm_prevalence", 0.0),
        "esa_status": "gbM_loss_control",
        "species_stats": species_stats,
    }
    return rows, summary


def write_output(rows: List[dict]) -> Path:
    out_path = OUT / "gbm_axis.tsv.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "record_type",
        "og_id",
        "ath_gene",
        "panel",
        "panel_size",
        "n_gbm",
        "gbm_frac",
        "esa_status",
    ]
    with gzip.open(out_path, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def write_log(summary: dict, out_path: Path) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track §5.4 — gbM axis",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 34-species panel",
        "",
        f"- Species with Table S4 sheets loaded: **{summary['n_panel_species']}** / 34",
        f"- OG summary rows (Brassicaceae5 orthology): **{summary['n_og_rows']:,}**",
        f"- Ath-anchored gene rows: **{summary['n_ath_gene_rows']:,}**",
        "",
        "## Esa — gbM-loss control",
        "",
        f"E. salsugineum in Table S4: **{summary['esa_n_gbm']:,}** CG-gbm genes of "
        f"**{summary['esa_n_genes']:,}** total "
        f"(prevalence {summary['esa_gbm_prevalence']:.4f}).",
        "",
        f"**`esa_status=gbM_loss_control`** — Esa is recorded explicitly as the gbM-loss "
        "phenotype control (predominantly UM/unmethylated gene bodies), not missing data.",
        "",
        "## Species gbM prevalence (top Brassicaceae)",
        "",
        "| species | n_genes | n_gbm | prevalence |",
        "|---------|---------|-------|------------|",
    ]
    for code in ("Ath", "Cru", "Aly", "Bol", "Esa"):
        st = summary["species_stats"].get(code, {})
        if st:
            lines.append(
                f"| {code} | {st['n_genes']:,} | {st['n_gbm']:,} | {st['gbm_prevalence']:.4f} |"
            )
    lines += [
        "",
        "## Note on panel_size=34",
        "",
        "Full 34-species per-OG ortholog projection requires Niederhuth cross-species "
        "orthogroups (not in repo). Current `gbm_frac` for OG rows uses Brassicaceae5 "
        "OrthoFinder + per-species Table S4 lookups. Species-level prevalence for all "
        f"{summary['n_panel_species']} loaded panel species is reported above.",
        "",
        f"**Output:** `{out_path.relative_to(REPO)}`",
        "",
    ]
    LOG.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="§5.4 gbM axis")
    parser.add_argument("--skip-ath-genes", action="store_true", help="OG summaries only")
    args = parser.parse_args()

    if not PART_A.is_file():
        raise SystemExit(f"Missing {PART_A}")
    if not OG_PATH.is_file():
        raise SystemExit(f"Missing {OG_PATH}")

    gene_classes, _ = load_table_s4()
    rows, summary = build_gbm_axis(gene_classes, include_ath_genes=not args.skip_ath_genes)
    out_path = write_output(rows)
    write_log(summary, out_path)
    print(f"Wrote {out_path}")
    print(
        f"panel_species={summary['n_panel_species']} "
        f"esa_gbm={summary['esa_n_gbm']}/{summary['esa_n_genes']} "
        f"esa_status={summary['esa_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
