#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


SPECIES_MAP = {
    "Cru": "Capsella_rubella_Monte_Gargano",
    "Ath": "Arabidopsis_thaliana_Col-0",
    "Aly": "Arabidopsis_lyrata_MN47",
    "Bol": "Brassica_oleracea_TO1000DH3",
    "Fve": "Fragaria_vesca_Hawaii-4-F7",
    "Osa": "Oryza_sativa_Nipponbare",
    "Ptr": "Populus_trichocarpa_Nisqually-1",
    "Sly": "Solanum_lycopersicum_Heinz-1706-BG",
    "Stu": "Solanum_tuberosum_DM_1-3-516-R44",
    "Sbi": "Sorghum_bicolor_RTx430",
}

DEFAULT_TSVS = [
    "~/raw_data/GSE299028_SupplementalDataFile1_4_brassicaceae_filtered_annotated_peaks_with_cscores.tsv",
]
DEFAULT_TARGET_SPECIES = ["Ath", "Aly", "Cru", "Bol"]


def expand_path(path: str) -> Path:
    return Path(os.path.expanduser(path)).resolve()


def parse_at_gene_id(tf: str) -> str:
    match = re.search(r"AT\dG\d{5}", str(tf), flags=re.IGNORECASE)
    return match.group(0).upper() if match else str(tf)


def iter_baumgart_chunks(tsv_paths: Iterable[Path], chunksize: int) -> Iterable[pd.DataFrame]:
    usecols = ["species", "tf", "peak_name", "c_score"]
    for path in tsv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing TSV: {path}")
        reader = pd.read_csv(path, sep="\t", usecols=usecols, chunksize=chunksize)
        for chunk in reader:
            yield chunk


def resolve_species(codes_or_names: List[str]) -> List[str]:
    return [SPECIES_MAP.get(value, value) for value in codes_or_names]


def summarize_tfs(tsv_paths: List[Path], target_species: List[str], chunksize: int) -> pd.DataFrame:
    target_species_set = set(target_species)
    stats: Dict[str, Dict[str, object]] = defaultdict(
        lambda: {
            "species": set(),
            "total_peaks": 0,
            "cscore_sum": 0.0,
            "cscore_n": 0,
            "c1_count": 0,
            "c4_count": 0,
        }
    )
    seen_peaks: Set[Tuple[str, str, str]] = set()

    for chunk in iter_baumgart_chunks(tsv_paths, chunksize):
        chunk = chunk[chunk["species"].isin(target_species_set)].copy()
        if chunk.empty:
            continue
        chunk = chunk.dropna(subset=["tf", "species", "peak_name", "c_score"])
        chunk["tf"] = chunk["tf"].astype(str)
        chunk["species"] = chunk["species"].astype(str)
        chunk["peak_name"] = chunk["peak_name"].astype(str)
        chunk["c_score"] = pd.to_numeric(chunk["c_score"], errors="coerce")
        chunk = chunk.dropna(subset=["c_score"])
        chunk = chunk.drop_duplicates(subset=["tf", "species", "peak_name"])

        for row in chunk.itertuples(index=False):
            key = (row.tf, row.species, row.peak_name)
            if key in seen_peaks:
                continue
            seen_peaks.add(key)

            c_score = float(row.c_score)
            tf_stats = stats[row.tf]
            species_set = tf_stats["species"]
            assert isinstance(species_set, set)
            species_set.add(row.species)
            tf_stats["total_peaks"] = int(tf_stats["total_peaks"]) + 1
            tf_stats["cscore_sum"] = float(tf_stats["cscore_sum"]) + c_score
            tf_stats["cscore_n"] = int(tf_stats["cscore_n"]) + 1
            if c_score == 1:
                tf_stats["c1_count"] = int(tf_stats["c1_count"]) + 1
            if c_score == 4:
                tf_stats["c4_count"] = int(tf_stats["c4_count"]) + 1

    rows = []
    for tf, tf_stats in stats.items():
        species_set = tf_stats["species"]
        assert isinstance(species_set, set)
        cscore_n = int(tf_stats["cscore_n"])
        if cscore_n == 0:
            continue
        rows.append(
            {
                "tf": tf,
                "at_gene_id": parse_at_gene_id(tf),
                "total_peaks": int(tf_stats["total_peaks"]),
                "n_species": len(species_set),
                "species": ",".join(sorted(species_set)),
                "mean_cscore": float(tf_stats["cscore_sum"]) / cscore_n,
                "frac_c4": int(tf_stats["c4_count"]) / cscore_n,
                "frac_c1": int(tf_stats["c1_count"]) / cscore_n,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out[out["n_species"] >= 3].copy()
    return out.sort_values(["total_peaks", "n_species"], ascending=[False, False]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify high-coverage Baumgart TF candidates across selected Baumgart species."
    )
    parser.add_argument(
        "--tsvs",
        nargs="+",
        default=DEFAULT_TSVS,
        help="Baumgart c-score TSV/TSV.GZ files. Defaults to the 4-species supplemental file.",
    )
    parser.add_argument(
        "--target-species",
        nargs="+",
        default=DEFAULT_TARGET_SPECIES,
        help="Species codes or exact Baumgart species names. Defaults to Ath Aly Cru Bol.",
    )
    parser.add_argument(
        "--output",
        default="~/petal-benchmark/results/tf_family_candidates.csv",
        help="Output CSV for TF candidate summary.",
    )
    parser.add_argument("--chunksize", type=int, default=250_000, help="Rows per pandas chunk.")
    parser.add_argument("--top-n", type=int, default=30, help="Number of TFs to print.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tsv_paths = [expand_path(path) for path in args.tsvs]
    target_species = resolve_species(args.target_species)
    output = expand_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    summary = summarize_tfs(tsv_paths, target_species=target_species, chunksize=args.chunksize)
    summary.to_csv(output, index=False)

    print("Top TF candidates by unique peak count across target species:")
    print("Target species:", ", ".join(target_species))
    if summary.empty:
        print("No TFs found in at least 3 target species.")
    else:
        cols = ["tf", "at_gene_id", "total_peaks", "n_species", "mean_cscore", "frac_c4", "frac_c1"]
        print(summary.loc[:, cols].head(args.top_n).to_string(index=False))
    print()
    print(f"Saved TF family candidates to: {output}")
    print("NOTE: Please look up AT gene IDs on TAIR to confirm WRKY/MYB/NAC/ERF family assignments.")


if __name__ == "__main__":
    main()
