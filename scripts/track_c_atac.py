#!/usr/bin/env python3
"""Track C scaffold: snATAC pseudobulk from GSE332675 h5ads + bulk ACR prep.
Runs when h5ads are present; otherwise writes PENDING status.
"""
from __future__ import annotations
import gzip
import json
import sys
from pathlib import Path

REPO = Path("/global/scratch/users/krishijaladi/petal-benchmark")
RAW = REPO / "data/raw/GSE332675"
OUT = REPO / "data/processed/atac"
LOG = REPO / "data/logs/track_c_status.md"
OUT.mkdir(parents=True, exist_ok=True)

CRU_H5 = [
    "GSE332675_anndata_object.snATAC_Capsella_rubella_flower_buds_combined.h5ad",
    "GSE332675_anndata_object.snATAC_Capsella_rubella_mature_leaf_combined.h5ad",
    "GSE332675_anndata_object.snATAC_Capsella_rubella_root_combined.h5ad",
    "GSE332675_anndata_object.snATAC_Capsella_rubella_shoot.h5ad",
]
ATH_H5 = [
    "GSE332675_anndata_object.snATAC_Athaliana_flower_buds_combined.h5ad",
    "GSE332675_anndata_object.snATAC_Athaliana_mature_leaf_combined.h5ad",
    "GSE332675_anndata_object.snATAC_Athaliana_seedling_combined.h5ad",
]

def chromsizes(path: Path) -> dict:
    d = {}
    for line in path.open():
        c, L = line.split()[:2]
        d[c] = int(L)
    return d

def check_files(names):
    ready, missing = [], []
    for n in names:
        p = RAW / n
        if p.is_file() and p.stat().st_size > 1_000_000:
            ready.append(p)
        else:
            missing.append(n)
    return ready, missing

def extract_macs3_peaks(h5_path: Path, chrom: dict, species: str, tissue: str):
    """Extract uns['macs3'] peaks if anndata available; else skip."""
    try:
        import anndata as ad
    except ImportError:
        return None, "anndata_not_installed"
    try:
        import scanpy as sc  # noqa
    except ImportError:
        pass
    a = ad.read_h5ad(h5_path, backed="r")
    n_obs = int(a.n_obs) if hasattr(a, "n_obs") else int(a.shape[0])
    n_var = int(getattr(a, "n_vars", getattr(a, "n_var", a.shape[1])))
    report = {
        "file": h5_path.name,
        "n_obs": n_obs,
        "n_var": n_var,
        "obs_cols": list(a.obs.columns),
        "uns_keys": list(a.uns.keys()) if hasattr(a, "uns") else [],
    }
    # reference lengths
    ref = None
    for k in ("reference_sequences", "reference_genome", "genome"):
        if k in a.uns:
            ref = a.uns[k]
            break
    report["ref_uns_key_present"] = ref is not None

    peaks_out = OUT / f"{species}_{tissue}_macs3_peaks.bed.gz"
    n_peaks = 0
    n_oob = 0
    n_miss = 0
    if "macs3" in a.uns:
        macs = a.uns["macs3"]
        # macs3 often dict cluster -> dataframe-like
        rows = []
        if isinstance(macs, dict):
            for cluster, df in macs.items():
                try:
                    import pandas as pd
                    if not isinstance(df, pd.DataFrame):
                        df = pd.DataFrame(df)
                except Exception:
                    continue
                for _, r in df.iterrows():
                    # common columns: Chromosome, Start, End or chrom/start/end
                    cols = {c.lower(): c for c in df.columns}
                    chrom_c = cols.get("chromosome") or cols.get("chrom") or cols.get("chr")
                    start_c = cols.get("start")
                    end_c = cols.get("end")
                    if not (chrom_c and start_c and end_c):
                        continue
                    c = str(r[chrom_c]); s = int(r[start_c]); e = int(r[end_c])
                    if c not in chrom:
                        n_miss += 1
                        continue
                    if s < 0 or e > chrom[c] or s >= e:
                        n_oob += 1
                        continue
                    rows.append((c, s, e, f"{cluster}"))
                    n_peaks += 1
        with gzip.open(peaks_out, "wt") as f:
            for c, s, e, name in rows:
                f.write(f"{c}\t{s}\t{e}\t{name}\n")
        report["macs3_peaks"] = n_peaks
        report["macs3_oob"] = n_oob
        report["macs3_missing_chrom"] = n_miss
        report["peaks_path"] = str(peaks_out)
    else:
        report["macs3_peaks"] = 0
        report["note"] = "no uns/macs3"

    # leiden presence
    report["has_leiden"] = "leiden" in a.obs.columns
    a.file.close()
    return report, None

def main():
    cru_ready, cru_miss = check_files(CRU_H5)
    ath_ready, ath_miss = check_files(ATH_H5)
    bed_tar = REPO / "data/raw/GSE128434/GSE128434_BED_files.tar.gz"
    raw_tar = REPO / "data/raw/GSE128434/GSE128434_RAW.tar"

    lines = [
        "# Track C — ATAC status\n",
        f"**Updated:** auto\n",
        "## Downloads\n",
        f"- GSE128434 BED tar: {'OK' if bed_tar.is_file() else 'PENDING'} ({bed_tar})\n",
        f"- GSE128434 RAW tar (~22Gb BW): {'partial/OK' if raw_tar.is_file() else 'PENDING'} size={raw_tar.stat().st_size if raw_tar.is_file() else 0}\n",
        f"- Cru h5ads ready: {len(cru_ready)}/{len(CRU_H5)}; missing={cru_miss}\n",
        f"- Ath h5ads ready: {len(ath_ready)}/{len(ATH_H5)}; missing={ath_miss}\n",
        "## Pseudobulk / MACS3 extraction\n",
    ]

    reports = []
    if cru_ready or ath_ready:
        cru_chrom = chromsizes(REPO / "data/ref/assemblies/Cru/Cru.chrom.sizes")
        ath_chrom = chromsizes(REPO / "data/ref/assemblies/Ath/Ath.chrom.sizes")
        for p in cru_ready:
            tissue = p.name.split("Capsella_rubella_")[1].replace("_combined.h5ad","").replace(".h5ad","")
            rep, err = extract_macs3_peaks(p, cru_chrom, "Cru", tissue)
            reports.append({"species":"Cru","tissue":tissue,"err":err,"rep":rep})
        for p in ath_ready:
            tissue = p.name.split("Athaliana_")[1].replace("_combined.h5ad","").replace(".h5ad","")
            rep, err = extract_macs3_peaks(p, ath_chrom, "Ath", tissue)
            reports.append({"species":"Ath","tissue":tissue,"err":err,"rep":rep})

    if not reports:
        lines.append("- PENDING: waiting on h5ad downloads and/or anndata.\n")
    else:
        for r in reports:
            lines.append(f"### {r['species']} {r['tissue']}\n")
            if r["err"]:
                lines.append(f"- ERROR/SKIP: {r['err']}\n")
            else:
                lines.append(f"```\n{json.dumps(r['rep'], indent=2)}\n```\n")

    lines += [
        "## Bulk GSE128434 lift\n",
        "- Queued after BED/RAW land: lift to frozen assemblies; retain signal (bigwig) not just calls; report lift failure rate.\n",
        "## ACR conservation (§4.3)\n",
        "- Queues behind OrthoFinder — not started.\n",
    ]
    LOG.write_text("".join(lines))
    (OUT / "track_c_reports.json").write_text(json.dumps(reports, indent=2, default=str))
    print(f"Wrote {LOG}")
    print(f"cru_ready={len(cru_ready)} ath_ready={len(ath_ready)} reports={len(reports)}")

if __name__ == "__main__":
    main()
