#!/usr/bin/env python3
"""Track D — methylation: GSE75071 allc ingest + Niederhuth gene-class conversion."""
from __future__ import annotations

import argparse
import csv
import gzip
import statistics
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
RAW_GSE = REPO / "data/raw/GSE75071"
RAW_NIED = REPO / "data/raw/Niederhuth"
OUT = REPO / "data/processed/methylation"
GENE_CLASSES = OUT / "gene_classes"
LOG_DIR = REPO / "data/logs"
STATUS = LOG_DIR / "track_d_status.md"

SPECIES = {
    "Cru": {
        "input": RAW_GSE / "GSM1942119_C_rubella_allc_total.tsv.gz",
        "chrom_sizes": REPO / "data/ref/assemblies/Cru/Cru.chrom.sizes",
        "out": OUT / "Cru_allc_sites.tsv.gz",
        "chrom_map": None,
    },
    "Ath": {
        "input": RAW_GSE / "GSM1942117_A_thaliana_allc_total.tsv.gz",
        "chrom_sizes": REPO / "data/ref/assemblies/Ath/Ath.chrom.sizes",
        "out": OUT / "Ath_allc_sites.tsv.gz",
        "chrom_map": lambda c: f"Chr{c}" if c.isdigit() else c,
    },
}

NIEDERHUTH_SHEETS = {
    "Ath": ("TableS4_partA_Ath_to_Ljaponicus.xlsx", "A. thaliana"),
    "Cru": ("TableS4_partA_Ath_to_Ljaponicus.xlsx", "C. rubella"),
}

CLASS_MAP = {
    "CG-gbm": "gbM",
    "CHG-gene": "teM",
    "CHH-gene": "teM",
    "UM": "UM",
}

OUT_COLS = [
    "chrom",
    "pos",
    "strand",
    "mc_class",
    "context",
    "mc_count",
    "total",
    "methylated",
    "fraction",
]


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def mc_context(mc_class: str) -> str:
    """Derive CG / CHG / CHH from allc trinucleotide (cytosine is first base)."""
    if len(mc_class) != 3 or mc_class[0] != "C":
        return "UNK"
    if mc_class[1] == "G":
        return "CG"
    if mc_class[2] == "G":
        return "CHG"
    return "CHH"


def ingest_allc(
    species: str,
    input_path: Path,
    chrom_sizes_path: Path,
    output_path: Path,
    chrom_map=None,
) -> dict:
    sizes = load_chrom_sizes(chrom_sizes_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_oob = 0
    chroms_seen: set = set()
    by_context: Counter = Counter()
    coverages: List[int] = []

    with gzip.open(input_path, "rt") as fin, gzip.open(output_path, "wt", newline="") as fout:
        reader = csv.DictReader(fin, delimiter="\t")
        writer = csv.DictWriter(fout, fieldnames=OUT_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()

        for row in reader:
            n_in += 1
            chrom = row["chr"] if "chr" in row else row.get("chrom", "")
            if chrom_map:
                chrom = chrom_map(chrom)

            pos = int(row["pos"])
            total = int(row["total"])
            mc_count = int(row["mc_count"])
            mc_class = row["mc_class"]
            context = mc_context(mc_class)

            chrom_len = sizes.get(chrom)
            if chrom_len is None or pos < 1 or pos > chrom_len:
                n_oob += 1
                continue

            fraction = mc_count / total if total else 0.0
            writer.writerow(
                {
                    "chrom": chrom,
                    "pos": pos,
                    "strand": row["strand"],
                    "mc_class": mc_class,
                    "context": context,
                    "mc_count": mc_count,
                    "total": total,
                    "methylated": row["methylated"],
                    "fraction": f"{fraction:.6f}",
                }
            )
            n_out += 1
            chroms_seen.add(chrom)
            by_context[context] += 1
            if n_out <= 5_000_000 or n_out % 1_000_000 == 0:
                coverages.append(total)

    med_cov = int(statistics.median(coverages)) if coverages else 0
    return {
        "species": species,
        "input": str(input_path.relative_to(REPO)),
        "output": str(output_path.relative_to(REPO)),
        "n_in": n_in,
        "n_out": n_out,
        "n_oob": n_oob,
        "n_chroms": len(chroms_seen),
        "by_context": dict(by_context),
        "median_coverage": med_cov,
    }


def _xlsx_sheet_path(z: zipfile.ZipFile, sheet_name: str) -> str:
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


def convert_niederhuth_gene_classes() -> dict:
    GENE_CLASSES.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, dict] = {}

    for sp, (xlsx_name, sheet_name) in NIEDERHUTH_SHEETS.items():
        xlsx = RAW_NIED / xlsx_name
        if not xlsx.is_file():
            summary[sp] = {"status": "PENDING", "reason": f"missing {xlsx_name}"}
            continue

        buckets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        with zipfile.ZipFile(xlsx) as z:
            target, ss = _xlsx_sheet_path(z, sheet_name)
            sh = ET.fromstring(z.read(target))
            rows = sh.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row")
            for row in rows[1:]:
                vals = _row_values(row, ss)
                if len(vals) < 2:
                    continue
                gene, raw_class = vals[0], vals[1]
                bucket = CLASS_MAP.get(raw_class)
                if bucket:
                    buckets[bucket].append((gene, raw_class))

        sp_counts = {}
        for bucket in ("gbM", "teM", "UM"):
            out_path = GENE_CLASSES / f"{sp}_{bucket}.tsv"
            genes = buckets.get(bucket, [])
            with out_path.open("w", newline="") as fh:
                w = csv.writer(fh, delimiter="\t", lineterminator="\n")
                w.writerow(["gene_id", "niederhuth_class"])
                for gene, raw_class in genes:
                    w.writerow([gene, raw_class])
            sp_counts[bucket] = len(genes)

        summary[sp] = {"status": "done", "counts": sp_counts, "sheet": sheet_name}

    return summary


def write_ingest_log(species: str, stats: dict) -> None:
    log_path = LOG_DIR / f"track_d_{species.lower()}_ingest.md"
    lines = [
        f"# Track D — {species} allc ingest",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"- **Input:** `{stats['input']}`",
        f"- **Output:** `{stats['output']}`",
        f"- **Sites (in → out):** {stats['n_in']:,} → {stats['n_out']:,}",
        f"- **OOB filtered:** {stats['n_oob']:,}",
        f"- **Chromosomes:** {stats['n_chroms']}",
        f"- **Median coverage:** {stats['median_coverage']}",
        "",
        "## Context counts",
        "",
        "| context | n_sites |",
        "|---------|---------|",
    ]
    for ctx in ("CG", "CHG", "CHH", "UNK"):
        if ctx in stats["by_context"]:
            lines.append(f"| {ctx} | {stats['by_context'][ctx]:,} |")
    log_path.write_text("\n".join(lines) + "\n")


def write_status(
    cru_stats: Optional[dict],
    ath_stats: Optional[dict],
    niederhuth: Optional[dict],
) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track D — Methylation status",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Cru assembly audit",
        "",
        "GSE75071 Cru allc assembly audit complete — see "
        "[gse75071_cru_allc_audit.md](gse75071_cru_allc_audit.md). "
        "**Verdict:** NOT Caprub1_0; 798 allc chroms are a subset of the verified "
        "853-scaffold Cru pin; **OOB = 0** vs pin.",
        "",
        "## GSE75071 allc ingest",
        "",
    ]

    if cru_stats:
        lines += [
            f"- **Cru:** DONE → `{cru_stats['output']}` "
            f"({cru_stats['n_out']:,} sites, {cru_stats['n_oob']} OOB). "
            f"Log: [track_d_cru_ingest.md](track_d_cru_ingest.md)",
        ]
    else:
        lines.append("- **Cru:** PENDING")

    ath_inputs = list(RAW_GSE.glob("GSM1942117_*")) + list(RAW_GSE.glob("GSM1942127_*"))
    if ath_stats:
        lines += [
            f"- **Ath:** DONE → `{ath_stats['output']}` "
            f"({ath_stats['n_out']:,} sites, {ath_stats['n_oob']} OOB). "
            f"Log: [track_d_ath_ingest.md](track_d_ath_ingest.md)",
        ]
    elif ath_inputs:
        lines.append("- **Ath:** IN PROGRESS (GSM1942117 present; using GSM1942117 for pin)")
    else:
        lines.append("- **Ath:** PENDING (await GSM1942117_* or GSM1942127_* in data/raw/GSE75071/)")

    lines += [
        "",
        "## gbM axis (§5.4)",
        "",
        "**QUEUED** — blocked on OrthoFinder completion; do not start gene-body methylation "
        "cross-species axis until ortholog groups are frozen.",
        "",
        "## Niederhuth Table S4 gene classes",
        "",
    ]

    if niederhuth:
        for sp, info in niederhuth.items():
            if info.get("status") == "done":
                c = info["counts"]
                lines.append(
                    f"- **{sp}:** DONE — gbM={c['gbM']:,}, teM={c['teM']:,}, UM={c['UM']:,} "
                    f"→ `data/processed/methylation/gene_classes/{sp}_{{gbM,teM,UM}}.tsv`"
                )
            else:
                lines.append(f"- **{sp}:** PENDING ({info.get('reason', '')})")
    else:
        lines.append("- **Ath/Cru:** PENDING (await Table S4 xlsx in data/raw/Niederhuth/)")

    STATUS.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Track D methylation ingest")
    parser.add_argument("--species", choices=["Cru", "Ath", "all"], default="all")
    parser.add_argument("--skip-niederhuth", action="store_true")
    args = parser.parse_args()

    targets = ["Cru", "Ath"] if args.species == "all" else [args.species]
    cru_stats = ath_stats = None

    for sp in targets:
        cfg = SPECIES[sp]
        if not cfg["input"].is_file():
            print(f"SKIP {sp}: missing {cfg['input']}")
            continue
        print(f"Ingesting {sp} ...")
        stats = ingest_allc(
            sp,
            cfg["input"],
            cfg["chrom_sizes"],
            cfg["out"],
            cfg["chrom_map"],
        )
        write_ingest_log(sp, stats)
        print(f"  {stats['n_out']:,} sites, OOB={stats['n_oob']}")
        if sp == "Cru":
            cru_stats = stats
        else:
            ath_stats = stats

    niederhuth = None
    if not args.skip_niederhuth and any(
        (RAW_NIED / fn).is_file() for fn in {v[0] for v in NIEDERHUTH_SHEETS.values()}
    ):
        print("Converting Niederhuth gene classes ...")
        niederhuth = convert_niederhuth_gene_classes()

    write_status(cru_stats, ath_stats, niederhuth)
    print(f"Status → {STATUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
