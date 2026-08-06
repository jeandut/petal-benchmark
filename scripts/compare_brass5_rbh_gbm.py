#!/global/scratch/users/krishijaladi/petal-benchmark/tools/orthofinder_venv/bin/python
"""Compare gbM conservation for Ath-anchored genes: Brassicaceae5 OrthoFinder vs RBH."""
import argparse
import csv
import gzip
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RBH_PATH = REPO / "data/ref/orthology/rbh_ath_anchored/rbh_wide.tsv.gz"
OF_OG_PATH = (
    REPO
    / "data/ref/orthofinder/Brassicaceae5/Results_Brassicaceae5/Orthogroups/Orthogroups.tsv"
)
OUT_PATH = REPO / "data/processed/methylation/brass5_of_vs_rbh_gbm.tsv.gz"
LOG_PATH = REPO / "data/logs/compare_brass5_rbh_gbm.md"

BRASSICACEAE5 = ("Ath", "Cru", "Aly", "Bol", "Esa")
GBM_CLASS = "CG-gbm"


def _import_gbm_helpers():
    sys.path.insert(0, str(REPO / "scripts"))
    from track_5_4_gbm_axis import (  # noqa: WPS433
        build_cru_id_map,
        is_gbm,
        load_orthogroups,
        load_table_s4,
    )

    return build_cru_id_map, is_gbm, load_orthogroups, load_table_s4


def normalize_ath_gene(gid: str) -> str:
    import re

    return re.sub(r"\.\d+$", "", gid.strip())


def load_rbh_wide(path):
    """ath_gene -> {species: ortholog_gene_id}."""
    rows = {}
    with gzip.open(path, "rt", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"No header in {path}")
        fields = list(reader.fieldnames)
        ath_col = "ath_gene" if "ath_gene" in fields else "Ath"
        if ath_col not in fields:
            raise ValueError(f"RBH wide table missing Ath anchor column; got {fields}")
        species_cols = [c for c in BRASSICACEAE5 if c in fields]
        if not species_cols:
            species_cols = [c for c in fields if c != ath_col]
        for row in reader:
            ath = normalize_ath_gene(row.get(ath_col, "") or "")
            if not ath:
                continue
            hits = {}
            hits["Ath"] = ath
            for sp in species_cols:
                raw = (row.get(sp) or "").strip()
                if raw and raw not in (".", "-", "NA", "nan"):
                    hits[sp] = raw if sp == "Cru" else normalize_ath_gene(raw)
            rows[ath] = hits
    return rows


def resolve_class(sp, gid, gene_classes, cru_map):
    cls = gene_classes.get(sp, {}).get(gid)
    if cls is not None:
        return cls
    if sp == "Cru":
        mapped = cru_map.get(gid)
        if mapped:
            return gene_classes.get("Cru", {}).get(mapped)
    return None


def gbm_panel_stats(ath_gene, orthologs, gene_classes, cru_map, is_gbm_fn):
    hits = []
    for sp in BRASSICACEAE5:
        gid = orthologs.get(sp)
        if sp == "Ath" and not gid:
            gid = ath_gene
        if not gid:
            continue
        cls = resolve_class(sp, gid, gene_classes, cru_map)
        if cls is not None:
            hits.append(cls)
    panel_size = len(hits)
    n_gbm = sum(1 for c in hits if is_gbm_fn(c))
    frac = round(n_gbm / panel_size, 6) if panel_size else 0.0
    return panel_size, n_gbm, frac


def of_orthologs_for_ath(ath_gene, og_genes, gene_to_og):
    og = gene_to_og.get("Ath", {}).get(ath_gene)
    if not og:
        return {"Ath": ath_gene}
    out = {}
    for sp in BRASSICACEAE5:
        ids = og_genes.get(og, {}).get(sp, set())
        if ids:
            out[sp] = sorted(ids)[0]
    if "Ath" not in out:
        out["Ath"] = ath_gene
    return out


def compare_methods():
    build_cru_id_map, is_gbm, load_orthogroups, load_table_s4 = _import_gbm_helpers()

    if not OF_OG_PATH.is_file():
        raise SystemExit(f"Missing OrthoFinder orthogroups: {OF_OG_PATH}")

    gene_classes, _ = load_table_s4()
    cru_map = build_cru_id_map(REPO / "data/ref/assemblies/Cru/Cru.gff3")
    og_genes, gene_to_og = load_orthogroups()
    rbh = load_rbh_wide(RBH_PATH)

    ath_of = set(gene_to_og.get("Ath", {}))
    ath_rbh = set(rbh)
    ath_both = sorted(ath_of & ath_rbh & set(gene_classes.get("Ath", {})))

    rows = []
    agree_n = agree_frac = 0
    for ath in ath_both:
        of_orth = of_orthologs_for_ath(ath, og_genes, gene_to_og)
        rbh_orth = rbh.get(ath, {})
        of_ps, of_ng, of_frac = gbm_panel_stats(ath, of_orth, gene_classes, cru_map, is_gbm)
        rbh_ps, rbh_ng, rbh_frac = gbm_panel_stats(ath, rbh_orth, gene_classes, cru_map, is_gbm)
        same_n = of_ng == rbh_ng
        same_frac = of_frac == rbh_frac
        if same_n:
            agree_n += 1
        if same_frac:
            agree_frac += 1
        rows.append(
            {
                "ath_gene": ath,
                "of_panel_size": of_ps,
                "of_n_gbm": of_ng,
                "of_gbm_frac": of_frac,
                "rbh_panel_size": rbh_ps,
                "rbh_n_gbm": rbh_ng,
                "rbh_gbm_frac": rbh_frac,
                "delta_n_gbm": of_ng - rbh_ng,
                "delta_gbm_frac": round(of_frac - rbh_frac, 6),
                "agree_n_gbm": int(same_n),
                "agree_gbm_frac": int(same_frac),
            }
        )

    summary = {
        "n_ath_of": len(ath_of),
        "n_ath_rbh": len(ath_rbh),
        "n_ath_both": len(ath_both),
        "agree_n_gbm": agree_n,
        "agree_gbm_frac": agree_frac,
        "agree_n_gbm_pct": round(100.0 * agree_n / len(ath_both), 2) if ath_both else 0.0,
        "agree_gbm_frac_pct": round(100.0 * agree_frac / len(ath_both), 2) if ath_both else 0.0,
    }
    return rows, summary


def write_output(rows):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ath_gene",
        "of_panel_size",
        "of_n_gbm",
        "of_gbm_frac",
        "rbh_panel_size",
        "rbh_n_gbm",
        "rbh_gbm_frac",
        "delta_n_gbm",
        "delta_gbm_frac",
        "agree_n_gbm",
        "agree_gbm_frac",
    ]
    with gzip.open(OUT_PATH, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return OUT_PATH


def write_log(summary, out_path):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Brassicaceae5 OF vs RBH — gbM conservation",
        "",
        f"- Ath genes (OF): **{summary['n_ath_of']:,}**",
        f"- Ath genes (RBH): **{summary['n_ath_rbh']:,}**",
        f"- Ath genes (both, with Table S4 class): **{summary['n_ath_both']:,}**",
        f"- Agree on `n_gbm`: **{summary['agree_n_gbm']:,}** ({summary['agree_n_gbm_pct']:.1f}%)",
        f"- Agree on `gbm_frac`: **{summary['agree_gbm_frac']:,}** ({summary['agree_gbm_frac_pct']:.1f}%)",
        "",
        f"**Output:** `{out_path.relative_to(REPO)}`",
        "",
    ]
    LOG_PATH.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Compare gbM conservation: Brassicaceae5 OrthoFinder vs RBH (Ath-anchored)"
    )
    args = parser.parse_args()

    if not RBH_PATH.is_file():
        print(
            f"SKIP: RBH wide table not found at {RBH_PATH.relative_to(REPO)}; "
            "run RBH pipeline first, then re-run this script.",
            file=sys.stderr,
        )
        return 0

    rows, summary = compare_methods()
    out_path = write_output(rows)
    write_log(summary, out_path)
    print(f"Wrote {out_path}")
    print(
        f"n_both={summary['n_ath_both']} "
        f"agree_n_gbm={summary['agree_n_gbm']} ({summary['agree_n_gbm_pct']:.1f}%) "
        f"agree_frac={summary['agree_gbm_frac']} ({summary['agree_gbm_frac_pct']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
