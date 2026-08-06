#!/usr/bin/env python3
"""Build Ath-anchored reciprocal best hit (RBH) ortholog tables from OrthoFinder U19 BLAST."""
from __future__ import annotations

import argparse
import csv
import gzip
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WD = REPO / "data/ref/orthofinder/U19/Results_Aug04/WorkingDirectory"
OUT = REPO / "data/ref/orthology/rbh_ath_anchored"
LOG = REPO / "data/logs/rbh_ath_anchored.md"

ATH_IDX = 2
BLAST_COLS = (
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "mismatch",
    "gapopen",
    "qstart",
    "qend",
    "sstart",
    "send",
    "evalue",
    "bitscore",
)


def load_species_ids(path: Path) -> dict[int, str]:
    idx_to_code: dict[int, str] = {}
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            idx_s, fa = line.split(":", 1)
            idx_to_code[int(idx_s)] = fa.replace(".fa", "").strip()
    return idx_to_code


def normalize_ath_gene(token: str) -> str:
    if re.match(r"^AT\dG\d{5}(\.\d+)?$", token):
        return token.split(".")[0]
    return token


def gene_name_from_header(header: str, species_idx: int) -> str:
    token = header.lstrip(">").split()[0]
    if species_idx == ATH_IDX:
        return normalize_ath_gene(token)
    return token


def load_sequence_maps(path: Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Return of_id->gene, gene->of_id (Ath only, one representative), ordered Ath genes."""
    of_to_gene: dict[str, str] = {}
    ath_gene_to_of: dict[str, str] = {}
    ath_genes_ordered: list[str] = []

    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            of_id, header = line.split(": ", 1)
            sp_idx = int(of_id.split("_", 1)[0])
            gene = gene_name_from_header(header, sp_idx)
            of_to_gene[of_id] = gene
            if sp_idx == ATH_IDX:
                if gene not in ath_gene_to_of:
                    ath_gene_to_of[gene] = of_id
                    ath_genes_ordered.append(gene)

    return of_to_gene, ath_gene_to_of, ath_genes_ordered


def load_best_hits(path: Path) -> dict[str, tuple[str, float, float]]:
    """Best hit per query: min evalue, tiebreak max bitscore."""
    best: dict[str, tuple[str, float, float]] = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 12:
                continue
            qseqid, sseqid = parts[0], parts[1]
            evalue = float(parts[10])
            bitscore = float(parts[11])
            prev = best.get(qseqid)
            if prev is None or evalue < prev[1] or (evalue == prev[1] and bitscore > prev[2]):
                best[qseqid] = (sseqid, evalue, bitscore)
    return best


def find_rbh_for_pair(
    working_dir: Path,
    species_idx: int,
    of_to_gene: dict[str, str],
) -> list[tuple[str, str, float, float, float, float]]:
    fwd_path = working_dir / f"Blast{ATH_IDX}_{species_idx}.txt.gz"
    rev_path = working_dir / f"Blast{species_idx}_{ATH_IDX}.txt.gz"
    if not fwd_path.is_file() or not rev_path.is_file():
        raise FileNotFoundError(f"Missing BLAST pair for species {species_idx}: {fwd_path} / {rev_path}")

    fwd = load_best_hits(fwd_path)
    rev = load_best_hits(rev_path)

    rows: list[tuple[str, str, float, float, float, float]] = []
    for ath_of, (sp_of, fwd_e, fwd_b) in fwd.items():
        rev_hit = rev.get(sp_of)
        if rev_hit is None or rev_hit[0] != ath_of:
            continue
        ath_gene = of_to_gene.get(ath_of, ath_of)
        sp_gene = of_to_gene.get(sp_of, sp_of)
        rows.append((ath_gene, sp_gene, fwd_e, fwd_b, rev_hit[1], rev_hit[2]))

    rows.sort(key=lambda r: r[0])
    return rows


def write_pair_tsv(path: Path, rows: list[tuple[str, str, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(
            ["ath_gene", "ortholog_id", "fwd_evalue", "fwd_bitscore", "rev_evalue", "rev_bitscore"]
        )
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-dir", type=Path, default=WD)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    working_dir = args.working_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    species_ids = load_species_ids(working_dir / "SpeciesIDs.txt")
    of_to_gene, _, ath_genes = load_sequence_maps(working_dir / "SequenceIDs.txt")
    n_ath_genes = len(ath_genes)

    non_ath = sorted(i for i in species_ids if i != ATH_IDX)
    wide: dict[str, dict[str, str]] = {g: {} for g in ath_genes}
    summary_rows: list[dict[str, object]] = []

    print(f"Ath genes: {n_ath_genes}")
    print(f"Species pairs: {len(non_ath)}")
    print()

    for sp_idx in non_ath:
        sp_code = species_ids[sp_idx]
        rbh_rows = find_rbh_for_pair(working_dir, sp_idx, of_to_gene)
        pair_path = out_dir / f"Ath_vs_{sp_code}.tsv.gz"
        write_pair_tsv(pair_path, rbh_rows)

        for ath_gene, sp_gene, *_ in rbh_rows:
            wide[ath_gene][sp_code] = sp_gene

        n_rbh = len(rbh_rows)
        n_ath_no_hit = n_ath_genes - n_rbh
        frac = n_rbh / n_ath_genes if n_ath_genes else 0.0
        summary_rows.append(
            {
                "species": sp_code,
                "species_idx": sp_idx,
                "n_rbh": n_rbh,
                "n_ath_genes": n_ath_genes,
                "n_ath_no_hit": n_ath_no_hit,
                "frac_ath_with_rbh": f"{frac:.4f}",
            }
        )
        print(
            f"{sp_code:>4} (idx {sp_idx:2d}): n_rbh={n_rbh:5d}  "
            f"n_ath_no_hit={n_ath_no_hit:5d}  frac={frac:.4f}"
        )

    sp_codes = [species_ids[i] for i in non_ath]
    wide_path = out_dir / "rbh_wide.tsv.gz"
    with gzip.open(wide_path, "wt", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["ath_gene", *sp_codes])
        for ath_gene in ath_genes:
            writer.writerow([ath_gene, *[wide[ath_gene].get(c, "") for c in sp_codes]])

    summary_path = out_dir / "rbh_pair_summary.tsv"
    with summary_path.open("w", newline="") as fh:
        fieldnames = [
            "species",
            "species_idx",
            "n_rbh",
            "n_ath_genes",
            "n_ath_no_hit",
            "frac_ath_with_rbh",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)

    LOG.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with LOG.open("w") as fh:
        fh.write(f"# Ath-anchored RBH (OrthoFinder U19)\n\nGenerated: {ts}\n\n")
        fh.write(f"- Working dir: `{working_dir}`\n")
        fh.write(f"- Output dir: `{out_dir}`\n")
        fh.write(f"- Ath genes: {n_ath_genes}\n\n")
        fh.write("| species | idx | n_rbh | n_ath_no_hit | frac |\n")
        fh.write("|---|---:|---:|---:|---:|\n")
        for row in summary_rows:
            fh.write(
                f"| {row['species']} | {row['species_idx']} | {row['n_rbh']} | "
                f"{row['n_ath_no_hit']} | {row['frac_ath_with_rbh']} |\n"
            )

    print()
    print(f"Wrote pair tables, wide matrix, and summary under {out_dir}")
    print(f"Summary: {summary_path}")
    print(f"Log: {LOG}")


if __name__ == "__main__":
    main()
