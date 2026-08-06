#!/usr/bin/env python3
"""Track D: Cru (+Ath if present) GSE75071 allc ingest — retain context + coverage, no binarize."""
from __future__ import annotations
import gzip
from collections import Counter
from pathlib import Path

REPO = Path("/global/scratch/users/krishijaladi/petal-benchmark")
RAW = REPO / "data/raw/GSE75071"
OUT = REPO / "data/processed/methylation"
LOGD = REPO / "data/logs"
OUT.mkdir(parents=True, exist_ok=True)

def load_sizes(p: Path) -> dict:
    d = {}
    for line in p.open():
        c, L = line.split()[:2]
        d[c] = int(L)
    return d

def context_bin(mc_class: str) -> str:
    # allc mc_class like CGN / CHG / CHH or CGA etc.
    u = mc_class.upper()
    if u.startswith("CG"):
        return "CG"
    if len(u) >= 3 and u[1] == "H" and u[2] == "G":
        return "CHG"
    if len(u) >= 3 and u[1] == "H" and u[2] == "H":
        return "CHH"
    # fallback patterns
    if "CG" == u[:2]:
        return "CG"
    return "other"

def ingest(allc_path: Path, sizes: dict, out_path: Path, species: str) -> dict:
    n = 0
    n_oob = 0
    n_miss = 0
    by_ctx = Counter()
    covs = []
    chroms = set()
    with gzip.open(allc_path, "rt") as fin, gzip.open(out_path, "wt") as fout:
        header = fin.readline().rstrip("\n").split("\t")
        # expected: chr pos strand mc_class mc_count total methylated
        fout.write("chrom\tpos\tstrand\tmc_class\tcontext\tmc_count\ttotal\tfraction\tmethylated\n")
        for line in fin:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            chrom, pos_s, strand, mc_class, mc_count_s, total_s = p[:6]
            methylated = p[6] if len(p) > 6 else ""
            pos = int(pos_s)
            mc_count = int(float(mc_count_s))
            total = int(float(total_s))
            if chrom not in sizes:
                n_miss += 1
                continue
            if pos < 1 or pos > sizes[chrom]:
                n_oob += 1
                continue
            ctx = context_bin(mc_class)
            frac = (mc_count / total) if total > 0 else float("nan")
            # retain full precision fraction — do not binarize
            fout.write(
                f"{chrom}\t{pos}\t{strand}\t{mc_class}\t{ctx}\t{mc_count}\t{total}\t{frac:.6g}\t{methylated}\n"
            )
            n += 1
            by_ctx[ctx] += 1
            chroms.add(chrom)
            if total > 0 and n <= 5_000_000:  # sample for median-ish
                covs.append(total)
    covs.sort()
    med = covs[len(covs)//2] if covs else None
    return {
        "species": species,
        "input": str(allc_path),
        "output": str(out_path),
        "n_sites_written": n,
        "n_oob": n_oob,
        "n_missing_chrom": n_miss,
        "n_chroms": len(chroms),
        "by_context": dict(by_ctx),
        "median_coverage_sample": med,
        "coverage_sample_n": len(covs),
    }

def main():
    # status pointer to existing audit
    audit = LOGD / "gse75071_cru_allc_audit.md"
    status = LOGD / "track_d_status.md"
    assert audit.exists(), "Cru allc audit missing — required before ingest"
    status.write_text(
        "# Track D — Methylation status\n\n"
        "## Cru allc assembly audit (REQUIRED FIRST)\n\n"
        f"**DONE** — see [{audit.name}]({audit.name}). "
        "Verdict: **not Caprub1_0**; **798** chroms ⊆ verified **853**-scaffold Phytozome pin; "
        "**OOB=0** vs pin; majors OOB vs NCBI 773. **No lift required** for deep-core Cru ingest.\n\n"
        "## gbM axis (§5.4)\n\nQueues behind OrthoFinder — not started.\n"
    )

    cru_sizes = load_sizes(REPO / "data/ref/assemblies/Cru/Cru.chrom.sizes")
    cru_in = RAW / "GSM1942119_C_rubella_allc_total.tsv.gz"
    cru_out = OUT / "Cru_allc_sites.tsv.gz"
    print("Ingesting Cru...", flush=True)
    cru_stats = ingest(cru_in, cru_sizes, cru_out, "Cru")
    (LOGD / "track_d_cru_ingest.md").write_text(
        "# Track D — Cru allc ingest\n\n"
        f"```\n{cru_stats}\n```\n\n"
        "Fraction retained continuous (mc_count/total); not binarized. "
        "Contexts CG/CHG/CHH from mc_class.\n"
    )
    print(cru_stats, flush=True)

    # Ath — prefer Col-0 GSM1942127 if present else GSM1942117
    ath_sizes = load_sizes(REPO / "data/ref/assemblies/Ath/Ath.chrom.sizes")
    ath_candidates = [
        RAW / "GSM1942127_A_thaliana_Col_0_allc_total.tsv.gz",
        RAW / "GSM1942117_A_thaliana_allc_total.tsv.gz",
    ]
    ath_in = next((p for p in ath_candidates if p.is_file() and p.stat().st_size > 1000), None)
    if ath_in:
        print("Ingesting Ath...", flush=True)
        ath_out = OUT / "Ath_allc_sites.tsv.gz"
        ath_stats = ingest(ath_in, ath_sizes, ath_out, "Ath")
        (LOGD / "track_d_ath_ingest.md").write_text(
            f"# Track D — Ath allc ingest\n\n```\n{ath_stats}\n```\n"
        )
        print(ath_stats, flush=True)
        with status.open("a") as f:
            f.write(f"\n## Ath ingest\n\nDONE from `{ath_in.name}` → `{ath_out}`\n")
    else:
        with status.open("a") as f:
            f.write("\n## Ath ingest\n\nPENDING — allc not yet on disk.\n")

    with status.open("a") as f:
        f.write(f"\n## Cru ingest\n\nDONE → `{cru_out}` n_sites={cru_stats['n_sites_written']} "
                f"oob={cru_stats['n_oob']} chroms={cru_stats['n_chroms']}\n")

if __name__ == "__main__":
    main()
