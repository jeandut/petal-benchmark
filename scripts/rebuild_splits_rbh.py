#!/usr/bin/env python3
"""§2.5 homology-aware splits from Ath-anchored RBH clusters.

Each Ath gene + its RBH orthologs across U19 species form one cluster.
Orphan loci (no RBH anchor) use locus_hash_fallback.

Supersedes data/ref/splits.tsv (Brassicaceae5 og_id) for new work.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RBH_WIDE = REPO / "data/ref/orthology/rbh_ath_anchored/rbh_wide.tsv.gz"
OUT = REPO / "data/ref/splits_rbh_ath.tsv"
LOG = REPO / "data/logs/track_2_5_splits_rbh.md"
TF_DIR = REPO / "data/processed/tf_binding"


def cluster_split(cluster_id: str) -> str:
    h = int(hashlib.md5(cluster_id.encode()).hexdigest(), 16) % 1000
    if h < 700:
        return "train"
    if h < 850:
        return "val"
    return "test"


def load_rbh_clusters() -> tuple[dict[str, str], dict[str, set[str]], list[str]]:
    """Return gene->cluster_id, cluster->members, species columns."""
    gene_to_cluster: dict[str, str] = {}
    cluster_members: dict[str, set[str]] = defaultdict(set)
    species_cols: list[str] = []

    with gzip.open(RBH_WIDE, "rt") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        species_cols = [c for c in reader.fieldnames or [] if c != "ath_gene"]
        for row in reader:
            ath = row["ath_gene"].strip()
            if not ath:
                continue
            cid = f"rbh:{ath}"
            gene_to_cluster[f"Ath:{ath}"] = cid
            cluster_members[cid].add(f"Ath:{ath}")
            for sp in species_cols:
                gene = (row.get(sp) or "").strip()
                if not gene:
                    continue
                key = f"{sp}:{gene}"
                gene_to_cluster[key] = cid
                cluster_members[cid].add(key)

    return gene_to_cluster, cluster_members, species_cols


def collect_tf_orphans(gene_to_cluster: dict[str, str]) -> list[dict]:
    """Add TF peak loci not covered by RBH gene mapping (locus_hash_fallback)."""
    rows: list[dict] = []
    for path in sorted(TF_DIR.glob("*_peaks_normalized.tsv.gz")):
        sp = path.name.split("_")[0]
        with gzip.open(path, "rt") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                gene = (row.get("gene") or row.get("feature_id") or "").strip()
                if gene and gene.startswith("AT") and "." in gene:
                    gene = gene.split(".")[0]
                chrom = row.get("peak_chr", "")
                start = row.get("peak_start", "")
                end = row.get("peak_end", "")
                peak_key = f"TF|{sp}|{chrom}:{start}-{end}|{gene}"
                if gene:
                    gkey = f"{sp}:{gene}"
                    if gkey in gene_to_cluster:
                        continue
                lid = peak_key
                rows.append(
                    {
                        "locus_id": lid,
                        "species": sp,
                        "gene_id": gene or "NA",
                        "cluster_id": lid,
                        "split": cluster_split(lid),
                        "split_rule": "locus_hash_fallback",
                    }
                )
    return rows


def main() -> int:
    if not RBH_WIDE.is_file():
        raise SystemExit(f"Missing RBH wide table: {RBH_WIDE}")

    gene_to_cluster, cluster_members, species_cols = load_rbh_clusters()
    cluster_to_split = {cid: cluster_split(cid) for cid in cluster_members}

    rows: list[dict] = []
    for key, cid in sorted(gene_to_cluster.items()):
        sp, gene = key.split(":", 1)
        rows.append(
            {
                "locus_id": key,
                "species": sp,
                "gene_id": gene,
                "cluster_id": cid,
                "split": cluster_to_split[cid],
                "split_rule": "rbh_ath_anchored",
            }
        )

    n_rbh = len(rows)
    orphan_rows = collect_tf_orphans(gene_to_cluster)
    rows.extend(orphan_rows)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        fh.write("locus_id\tspecies\tgene_id\tcluster_id\tsplit\tsplit_rule\n")
        for r in rows:
            fh.write(
                f"{r['locus_id']}\t{r['species']}\t{r['gene_id']}\t"
                f"{r['cluster_id']}\t{r['split']}\t{r['split_rule']}\n"
            )

    # Checker: same cluster_id must have same split
    cluster_splits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        cluster_splits[r["cluster_id"]].add(r["split"])
    conflicts = [cid for cid, splits in cluster_splits.items() if len(splits) > 1]

    by_split = Counter(r["split"] for r in rows)
    by_rule = Counter(r["split_rule"] for r in rows)
    by_sp = Counter(r["species"] for r in rows)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(
        f"""# §2.5 RBH-anchored splits

Generated: {ts}

**Output:** `{OUT}` (supersedes `data/ref/splits.tsv` for new work)
**RBH source:** `{RBH_WIDE}`
**Method:** Ath-anchored RBH (`conservation_method=rbh_ath_anchored`); cluster = Ath gene + RBH partners.
**Fallback:** TF peak loci without RBH gene mapping → `locus_hash_fallback` (MD5 locus_id → 70/15/15).

## Counts

| metric | value |
|--------|------:|
| RBH gene loci | {n_rbh:,} |
| TF orphan loci | {len(orphan_rows):,} |
| **Total rows** | {len(rows):,} |
| clusters (RBH) | {len(cluster_members):,} |
| species columns | {len(species_cols)} |

**By split:** {dict(by_split)}
**By rule:** {dict(by_rule)}
**Top species (all rows):** {dict(sorted(by_sp.items(), key=lambda x: -x[1])[:10])}

## Checker

- cluster_id split conflicts: {len(conflicts)}
- **Result:** {"PASS" if not conflicts else "FAIL"}
"""
    )

    print(f"wrote {OUT} rows={len(rows)} rbh={n_rbh} orphans={len(orphan_rows)} conflicts={len(conflicts)}")
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
