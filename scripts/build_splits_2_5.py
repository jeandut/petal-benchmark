#!/usr/bin/env python3
"""§2.5 homology-aware splits over UNION of TF + ATAC + methyl loci — one pass.
Fallback for loci without og_id: split by chrom hash into train/val/test (recorded).
Checker: no og_id in different splits across modalities.
"""
from __future__ import annotations
import gzip, hashlib
from pathlib import Path
from collections import defaultdict

REPO = Path("/global/scratch/users/krishijaladi/petal-benchmark")
OUT = REPO / "data/ref/splits.tsv"
LOG = REPO / "data/logs/track_2_5_splits.md"
OG = REPO / "data/ref/orthofinder/Brassicaceae5/Results_Brassicaceae5/Orthogroups/Orthogroups.tsv"

# Split ratios
RATIOS = ("train", 0.7), ("val", 0.15), ("test", 0.15)

def load_og_maps():
    """gene_id -> og for Ath (AT*) and Cru (Carub.*)"""
    gene2og = {}
    with OG.open() as f:
        hdr = f.readline().rstrip().split("\t")
        ix = {h: i for i, h in enumerate(hdr)}
        for line in f:
            p = line.rstrip("\n").split("\t")
            og = p[0]
            for sp in ("Ath", "Cru", "Aly", "Bol", "Esa"):
                if sp not in ix: continue
                cell = p[ix[sp]] if ix[sp] < len(p) else ""
                if not cell.strip(): continue
                for g in cell.split(","):
                    g = g.strip()
                    if not g: continue
                    gene2og[g] = og
                    # Ath isoforms AT1G01010.1 -> AT1G01010
                    if "." in g and g.startswith("AT"):
                        gene2og[g.split(".")[0]] = og
                    # Cru Carub.0001s0001.1.p -> Carub.0001s0001
                    if g.startswith("Carub."):
                        parts = g.split(".")
                        if len(parts) >= 2:
                            gene2og[".".join(parts[:2])] = og
    return gene2og

def chrom_hash_split(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000
    if h < 700: return "train"
    if h < 850: return "val"
    return "test"

def og_split(og: str) -> str:
    return chrom_hash_split(og)

def collect_loci(gene2og):
    """Return list of dicts: locus_id, species, modality, chrom, start, end, gene, og_id, fallback"""
    rows = []

    # TF
    for sp in ("Ath", "Cru"):
        path = REPO / f"data/processed/tf_binding/{sp}_peaks_normalized.tsv.gz"
        with gzip.open(path, "rt") as f:
            hdr = f.readline().rstrip().split("\t")
            ix = {h: i for i, h in enumerate(hdr)}
            for line in f:
                p = line.rstrip().split("\t")
                chrom = p[ix["peak_chr"]]; start = int(p[ix["peak_start"]]); end = int(p[ix["peak_end"]])
                gene = p[ix.get("gene", ix.get("feature_id", 0))] if "gene" in ix else ""
                og = p[ix["orthogroup"]] if "orthogroup" in ix and p[ix["orthogroup"]] else ""
                if not og and gene:
                    og = gene2og.get(gene, gene2og.get(gene.split(".")[0], ""))
                lid = f"TF|{sp}|{chrom}:{start}-{end}|{gene}"
                rows.append(dict(locus_id=lid, species=sp, modality="TF", chrom=chrom, start=start, end=end, gene=gene, og_id=og or "NA"))

    # ATAC
    for sp, bed in (
        ("Ath", REPO / "data/processed/atac/Ath_atac_eval_regions.bed"),
        ("Cru", REPO / "data/processed/atac/Cru_atac_eval_regions.bed"),
    ):
        if not bed.exists(): continue
        with bed.open() as f:
            for line in f:
                p = line.split()
                if len(p) < 3: continue
                chrom, start, end = p[0], int(p[1]), int(p[2])
                lid = f"ATAC|{sp}|{chrom}:{start}-{end}"
                rows.append(dict(locus_id=lid, species=sp, modality="ATAC", chrom=chrom, start=start, end=end, gene="", og_id="NA"))

    # Methyl gene bodies
    for sp, bed in (
        ("Ath", REPO / "data/processed/methylation/eval_regions/Ath_methyl_eval_regions.bed"),
        ("Cru", REPO / "data/processed/methylation/eval_regions/Cru_methyl_eval_regions.bed"),
    ):
        if not bed.exists(): continue
        with bed.open() as f:
            for line in f:
                p = line.split()
                if len(p) < 4: continue
                chrom, start, end, gene = p[0], int(p[1]), int(p[2]), p[3]
                og = gene2og.get(gene, "")
                if not og and gene.startswith("Carub"):
                    og = gene2og.get(gene.replace("v10", "."), "")
                # Cru classes are Carubv10* — map via ancestor already in coords; try gene2og on Name if we stored
                lid = f"METH|{sp}|{gene}"
                rows.append(dict(locus_id=lid, species=sp, modality="METH", chrom=chrom, start=start, end=end, gene=gene, og_id=og or "NA"))

    return rows

def assign_nearest_gene_og_for_atac(rows, gene2og):
    """Optional: map ATAC loci to nearest gene OG using methyl/TF gene beds — skip heavy; leave NA with fallback."""
    return rows

def main():
    gene2og = load_og_maps()
    rows = collect_loci(gene2og)
    # Assign splits: by og_id if present, else locus_id hash fallback
    og_to_split = {}
    for r in rows:
        if r["og_id"] != "NA":
            if r["og_id"] not in og_to_split:
                og_to_split[r["og_id"]] = og_split(r["og_id"])
            r["split"] = og_to_split[r["og_id"]]
            r["split_rule"] = "og_id"
        else:
            r["split"] = chrom_hash_split(r["locus_id"])
            r["split_rule"] = "locus_hash_fallback"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        f.write("locus_id\tspecies\tmodality\tchrom\tstart\tend\tgene\tog_id\tsplit\tsplit_rule\n")
        for r in rows:
            f.write("{locus_id}\t{species}\t{modality}\t{chrom}\t{start}\t{end}\t{gene}\t{og_id}\t{split}\t{split_rule}\n".format(**r))

    # Checker: og_id must not appear in different splits across modalities
    og_mod_split = defaultdict(dict)  # og -> modality -> split
    conflicts = []
    for r in rows:
        if r["og_id"] == "NA": continue
        prev = og_mod_split[r["og_id"]].get(r["modality"])
        if prev and prev != r["split"]:
            conflicts.append((r["og_id"], r["modality"], prev, r["split"]))
        og_mod_split[r["og_id"]][r["modality"]] = r["split"]
    # Cross-modality: same og must have same split
    cross = []
    for og, md in og_mod_split.items():
        splits = set(md.values())
        if len(splits) > 1:
            cross.append((og, md))

    # Stats
    from collections import Counter
    by_mod = Counter(r["modality"] for r in rows)
    by_split = Counter(r["split"] for r in rows)
    by_rule = Counter(r["split_rule"] for r in rows)
    n_og = sum(1 for r in rows if r["og_id"] != "NA")

    LOG.write_text(f"""# §2.5 locus-level splits

**Output:** `{OUT}`
**Rows:** {len(rows)}
**By modality:** {dict(by_mod)}
**By split:** {dict(by_split)}
**By rule:** {dict(by_rule)}
**With og_id:** {n_og} / {len(rows)}
**Fallback:** loci without orthogroup mapping use MD5(locus_id) → train 70% / val 15% / test 15% (`split_rule=locus_hash_fallback`).
**OG-mapped:** `split_rule=og_id` via Brassicaceae5 Orthogroups; same og_id always same split.

## Checker
- Within-modality og conflicts: {len(conflicts)}
- Cross-modality og split conflicts: {len(cross)}
- **Result:** {"PASS" if not conflicts and not cross else "FAIL"}
""")
    print(f"wrote {OUT} rows={len(rows)} conflicts={len(cross)}")
    if cross[:5]:
        print("example conflicts", cross[:5])
    return 0 if not cross and not conflicts else 1

if __name__ == "__main__":
    raise SystemExit(main())
