#!/usr/bin/env python3
"""§6.2 eval manifest schema writer with Ath TE covariates."""
from __future__ import annotations

import csv
import gzip
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from scripts.baselines.io import REPO, WindowRecord
from scripts.provenance import write_run_sidecar

EVAL_SCHEMA_COLS = [
    "species_code",
    "og_id",
    "window_id",
    "chrom",
    "start",
    "end",
    "strand",
    "label",
    "split",
    "repeat_overlap_frac",
    "repeat_family",
    "modality",
    "conservation_bin",
    "gc_fraction",
    "git_sha",
    "data_version",
    "config_hash",
    "run_id",
]

PROVENANCE_COLS = ["git_sha", "data_version", "config_hash", "run_id"]

ATH_TE_BED = REPO / "data/ref/assemblies/Ath/Ath.TE.bed"
PEAK_COVARIATES = REPO / "data/processed/tf_binding/Ath_peaks_with_repeat_covariates.tsv.gz"


def _open_text(path: Path, mode: str = "rt"):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode)
    return path.open(mode)


def bedtools_intersect_te(records: Sequence[WindowRecord]) -> Dict[str, Dict[str, str]]:
    """Return window_id -> {repeat_overlap_frac, repeat_family} via bedtools."""
    coord_records = [r for r in records if r.has_coords]
    if not coord_records or not ATH_TE_BED.is_file():
        return {}
    if not shutil_which("bedtools"):
        return {}

    result: Dict[str, Dict[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="te_intersect_") as tmp:
        tmpdir = Path(tmp)
        windows_bed = tmpdir / "windows.bed"
        with windows_bed.open("w") as fh:
            for rec in coord_records:
                fh.write(f"{rec.chrom}\t{rec.start}\t{rec.end}\t{rec.window_id}\n")
        out = tmpdir / "intersect.tsv"
        with out.open("w") as outfh:
            subprocess.run(
                [
                    "bedtools", "intersect",
                    "-a", str(windows_bed),
                    "-b", str(ATH_TE_BED),
                    "-wo",
                ],
                check=False,
                stdout=outfh,
            )
        overlaps: Dict[str, float] = {}
        families: Dict[str, str] = {}
        if out.is_file():
            with out.open() as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 8:
                        continue
                    wid = parts[3]
                    win_len = max(1, int(parts[2]) - int(parts[1]))
                    ovl = int(parts[-1])
                    frac = min(1.0, ovl / win_len)
                    overlaps[wid] = max(overlaps.get(wid, 0.0), frac)
                    te_name = parts[7] if len(parts) > 7 else "TE"
                    families[wid] = te_name
        for rec in coord_records:
            result[rec.window_id] = {
                "repeat_overlap_frac": f"{overlaps.get(rec.window_id, 0.0):.4f}",
                "repeat_family": families.get(rec.window_id, "none"),
            }
    return result


def shutil_which(cmd: str) -> Optional[str]:
    import shutil

    return shutil.which(cmd)


def load_peak_covariate_lookup(gene_id: str) -> Dict[str, Dict[str, str]]:
    """Optional join from Ath_peaks_with_repeat_covariates by genomic key."""
    lookup: Dict[str, Dict[str, str]] = {}
    if not PEAK_COVARIATES.is_file():
        return lookup
    with gzip.open(PEAK_COVARIATES, "rt") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("tf", "").upper() != gene_id.upper():
                continue
            key = f"{row['peak_chr']}:{row['peak_start']}-{row['peak_end']}"
            lookup[key] = {
                "repeat_overlap_frac": row.get("repeat_overlap_frac", "0"),
                "repeat_family": row.get("repeat_family", "none"),
            }
    return lookup


def _provenance_fields(provenance: Optional[Dict[str, str]]) -> Dict[str, str]:
    if not provenance:
        return {col: "" for col in PROVENANCE_COLS}
    return {col: str(provenance.get(col, "")) for col in PROVENANCE_COLS}


def records_to_manifest_rows(
    records: Sequence[WindowRecord],
    species_code: str = "Ath",
    og_id: str = "AT1G19210",
    modality: str = "tf_binding",
    conservation_bin: str = "unknown",
    provenance: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    te_map = bedtools_intersect_te(records)
    peak_lookup = load_peak_covariate_lookup(og_id)
    prov_fields = _provenance_fields(provenance)
    rows: List[Dict[str, str]] = []
    for rec in records:
        te = te_map.get(rec.window_id, {})
        if rec.extra.get("peak_chr"):
            pk = f"{rec.extra['peak_chr']}:{rec.extra['peak_start']}-{rec.extra['peak_end']}"
            if pk in peak_lookup:
                te = peak_lookup[pk]
        elif rec.has_coords:
            pk = f"{rec.chrom}:{rec.start}-{rec.end}"
            if pk in peak_lookup:
                te = peak_lookup[pk]
        rows.append(
            {
                "species_code": species_code,
                "og_id": og_id,
                "window_id": rec.window_id,
                "chrom": rec.chrom or ".",
                "start": str(rec.start) if rec.start is not None else ".",
                "end": str(rec.end) if rec.end is not None else ".",
                "strand": rec.strand,
                "label": str(rec.label),
                "split": rec.split,
                "repeat_overlap_frac": te.get("repeat_overlap_frac", "0"),
                "repeat_family": te.get("repeat_family", "none"),
                "modality": modality,
                "conservation_bin": conservation_bin,
                "gc_fraction": f"{rec.gc_fraction():.6f}",
                **prov_fields,
            }
        )
    return rows


def _manifest_sidecar_path(path: Path) -> Path:
    path = Path(path)
    name = path.name
    if name.endswith(".tsv.gz"):
        stem = name[: -len(".tsv.gz")]
    elif name.endswith(".tsv"):
        stem = name[: -len(".tsv")]
    else:
        stem = path.stem
    return path.with_name(f"{stem}.run.json")


def write_manifest(
    path: Path,
    rows: Sequence[Dict[str, str]],
    *,
    provenance: Optional[Dict[str, str]] = None,
    config: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open_text(path, "wt") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVAL_SCHEMA_COLS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    if provenance is not None and config is not None:
        write_run_sidecar(
            _manifest_sidecar_path(path),
            config=config,
            provenance=provenance,
            extra=extra,
        )
    return path


def build_ath_tf_manifest(
    records: Sequence[WindowRecord],
    og_id: str = "AT1G19210",
    out_path: Optional[Path] = None,
    provenance: Optional[Dict[str, str]] = None,
    config: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> Path:
    if out_path is None:
        out_path = REPO / f"data/processed/eval/Ath_TF_{og_id}_manifest.tsv.gz"
    rows = records_to_manifest_rows(records, og_id=og_id, provenance=provenance)
    return write_manifest(
        out_path,
        rows,
        provenance=provenance,
        config=config,
        extra=extra,
    )
