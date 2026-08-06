#!/usr/bin/env python3
"""Normalize multiDAP TF peaks for breadth species (File2 panel).

Streams File2 TSV per species, validates coords against pinned chrom.sizes,
writes data/processed/tf_binding/{Sp}_peaks_normalized.tsv.gz.

Sbi is BLOCKED (multiDAP chromosome_* vs staged NCBIv3 Chr**) — no fake lift.
"""
from __future__ import annotations

import csv
import gzip
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEEP_TSV = (
    REPO
    / "data/raw/GSE299028/GSE299028_SupplementalDataFile2_10_plants_filtered_annotated_peaks_with_cscores.tsv.gz"
)
OUT_DIR = REPO / "data/processed/tf_binding"
LOG = REPO / "data/logs/tf_normalize_breadth.md"

# species_code -> (multiDAP species column, chrom.sizes path)
SPECIES = {
    "Aly": ("Arabidopsis_lyrata_MN47", REPO / "data/ref/assemblies/Aly/Aly.chrom.sizes"),
    "Bol": ("Brassica_oleracea_TO1000DH3", REPO / "data/ref/assemblies/Bol/Bol.chrom.sizes"),
    "Fve": ("Fragaria_vesca_Hawaii-4-F7", REPO / "data/ref/assemblies/Fve/Fve.chrom.sizes"),
    "Osa": ("Oryza_sativa_Nipponbare", REPO / "data/ref/assemblies/Osa/Osa.chrom.sizes"),
    "Ptr": ("Populus_trichocarpa_Nisqually-1", REPO / "data/ref/assemblies/Ptr/Ptr.chrom.sizes"),
    "Sly": ("Solanum_lycopersicum_Heinz-1706-BG", REPO / "data/ref/assemblies/Sly/Sly.chrom.sizes"),
    "Stu": ("Solanum_tuberosum_DM_1-3-516-R44", REPO / "data/ref/assemblies/Stu/Stu.chrom.sizes"),
}

BLOCKED = {
    "Sbi": "multiDAP uses chromosome_* (Phytozome v2.1); staged assembly is NCBIv3 Chr**. BLOCKED on tape 660288 — do not fake lift.",
}

OUTPUT_COLS = [
    "peak_chr",
    "peak_start",
    "peak_end",
    "peak_foldch",
    "peak_qscore",
    "peak_summit",
    "abs_peak_summit",
    "c_score",
    "og_targeted_frac",
    "tf",
    "gene",
    "orthogroup",
    "species",
]


def load_chrom_sizes(path: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def normalize_species(code: str, species_tsv: str, chrom_sizes_path: Path) -> dict:
    chrom_sizes = load_chrom_sizes(chrom_sizes_path)
    out_path = OUT_DIR / f"{code}_peaks_normalized.tsv.gz"

    n_input = 0
    n_written = 0
    n_missing_chrom = 0
    n_oob = 0
    n_oob_summit = 0
    missing_chroms: Counter = Counter()

    with gzip.open(out_path, "wt", newline="") as out_fh:
        writer = csv.DictWriter(out_fh, fieldnames=OUTPUT_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()

        with gzip.open(DEEP_TSV, "rt") as in_fh:
            reader = csv.DictReader(in_fh, delimiter="\t")
            for row in reader:
                if row["species"] != species_tsv:
                    continue
                n_input += 1
                chrom = row["peak_chr"]
                try:
                    start = int(row["peak_start"])
                    end = int(row["peak_end"])
                    abs_summit = int(row["abs_peak_summit"])
                except (TypeError, ValueError):
                    n_oob += 1
                    continue

                if chrom not in chrom_sizes:
                    n_missing_chrom += 1
                    missing_chroms[chrom] += 1
                    continue

                clen = chrom_sizes[chrom]
                if start < 0 or end > clen or start >= end:
                    n_oob += 1
                    continue
                if abs_summit < 0 or abs_summit >= clen:
                    n_oob_summit += 1
                    continue

                writer.writerow({col: row[col] if col != "species" else code for col in OUTPUT_COLS})
                n_written += 1

    dropped = n_input - n_written
    oob_rate = dropped / n_input if n_input else 0.0
    return {
        "code": code,
        "species_tsv": species_tsv,
        "n_input": n_input,
        "n_written": n_written,
        "n_missing_chrom": n_missing_chrom,
        "n_oob": n_oob,
        "n_oob_summit": n_oob_summit,
        "oob_rate": oob_rate,
        "missing_chroms_top": dict(missing_chroms.most_common(5)),
        "out_path": str(out_path),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats: list[dict] = []
    for code, (species_tsv, chrom_path) in SPECIES.items():
        if not chrom_path.is_file():
            print(f"SKIP {code}: missing {chrom_path}")
            continue
        st = normalize_species(code, species_tsv, chrom_path)
        stats.append(st)
        print(f"{code}: input={st['n_input']:,} written={st['n_written']:,} oob_rate={st['oob_rate']:.4%}")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# TF normalize — breadth species\n\nGenerated: {ts}\n",
        f"**Source:** `{DEEP_TSV}`\n",
        "**Lift:** peaks called on same pinned assemblies; validation = chrom.sizes OOB filter (drop OOB).\n",
        "**Note:** Ath/Cru normalized earlier via `track_b_tf_binding.py` (full column set).\n",
        "\n## Per-species\n\n",
        "| code | n_input | n_written | missing_chrom | oob/other | oob_summit | oob_rate | output |\n",
        "|------|--------:|----------:|--------------:|----------:|-----------:|---------:|--------|\n",
    ]
    for st in stats:
        lines.append(
            f"| {st['code']} | {st['n_input']:,} | {st['n_written']:,} | "
            f"{st['n_missing_chrom']:,} | {st['n_oob']:,} | {st['n_oob_summit']:,} | {st['oob_rate']:.4%} | "
            f"`{st['out_path']}` |\n"
        )
        if st["missing_chroms_top"]:
            lines.append(f"\n**{st['code']} top missing chroms:** {st['missing_chroms_top']}\n")

    lines.append("\n## Blocked\n\n")
    for code, reason in BLOCKED.items():
        lines.append(f"- **{code}:** {reason}\n")

    LOG.write_text("".join(lines))
    print(f"Wrote {LOG}")


if __name__ == "__main__":
    main()
