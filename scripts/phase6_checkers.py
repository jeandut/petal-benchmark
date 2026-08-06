#!/usr/bin/env python3
"""Phase 6 checkers: assembly, split consistency, covariate completeness (§6.2)."""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "data/ref/assembly_registry.tsv"
SPLITS = REPO / "data/ref/splits.tsv"
LOG = REPO / "data/logs/phase6_checkers.md"

# §6.2 eval row schema — required columns for MCC-ready eval manifests
EVAL_REQUIRED_COLS = [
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
]

# Soft-required until TE annotation wired
TE_SOFT_COLS = ["repeat_overlap_frac", "repeat_family"]

DEFAULT_CHECK_PATHS = [
    REPO / "data/processed/tf_binding/Ath_peaks_normalized.tsv.gz",
    REPO / "data/processed/tf_binding/Cru_peaks_normalized.tsv.gz",
    REPO / "data/processed/atac/Ath_GSE128434_ACRs.bed.gz",
    REPO / "data/processed/methylation/eval_regions/Ath_methyl_eval_regions.bed",
    REPO / "data/processed/methylation/eval_regions/Cru_methyl_eval_regions.bed",
]


@dataclass
class CheckResult:
    name: str
    status: str  # PASS, FAIL, SKIP, SOFT_FAIL
    message: str
    details: List[str] = field(default_factory=list)


def load_assembly_registry() -> Dict[str, dict]:
    """species_code -> {chromsizes_path, ...}."""
    reg: Dict[str, dict] = {}
    with REGISTRY.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            code = row.get("species_code", "").strip()
            if not code:
                continue
            cs = row.get("chromsizes_path", "").strip()
            if cs and not cs.startswith("/"):
                cs = str(REPO / cs)
            reg[code] = {
                "species": row.get("species", ""),
                "chromsizes_path": cs,
                "status": row.get("status", ""),
            }
    return reg


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    if not path.is_file():
        return sizes
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def infer_species_from_path(path: Path) -> Optional[str]:
    name = path.name
    for code in ("Ath", "Cru", "Aly", "Bol", "Esa", "Osa", "Ptr", "Sbi", "Sly", "Fve"):
        if name.startswith(code + "_") or f"_{code}_" in name or name.startswith(code):
            return code
    return None


def detect_file_format(path: Path) -> str:
    if path.suffix == ".gz":
        inner = path.stem
        if inner.endswith(".bed"):
            return "bed"
        if inner.endswith(".tsv"):
            return "tsv"
    if path.suffix == ".bed":
        return "bed"
    if path.suffix == ".tsv":
        return "tsv"
    return "unknown"


def iter_bed_rows(path: Path) -> Iterable[Tuple[str, int, int]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#") or line.startswith("track"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if parts[0] in ("chrom", "peak_chr", "chr"):
                continue
            try:
                yield parts[0], int(parts[1]), int(parts[2])
            except ValueError:
                continue


def iter_tsv_coords(path: Path) -> Iterable[Tuple[str, int, int]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            return
        chrom_col = None
        start_col = None
        end_col = None
        for c in reader.fieldnames:
            cl = c.lower()
            if cl in ("chrom", "chr", "peak_chr", "seqid"):
                chrom_col = c
            elif cl in ("start", "peak_start"):
                start_col = c
            elif cl in ("end", "peak_end"):
                end_col = c
        if not (chrom_col and start_col and end_col):
            return
        for row in reader:
            try:
                yield row[chrom_col], int(row[start_col]), int(row[end_col])
            except (ValueError, KeyError):
                continue


def check_assembly(
    paths: Sequence[Path],
    registry: Dict[str, dict],
) -> CheckResult:
    result = CheckResult("assembly", "PASS", "All coordinates on registered assemblies")
    total_rows = 0
    bad_chroms: Counter = Counter()
    oob = 0
    missing_registry: List[str] = []

    for path in paths:
        if not path.is_file():
            result.details.append(f"SKIP missing: {path.relative_to(REPO)}")
            continue
        species = infer_species_from_path(path)
        if not species or species not in registry:
            missing_registry.append(str(path.relative_to(REPO)))
            continue
        cs_path = Path(registry[species]["chromsizes_path"])
        sizes = load_chrom_sizes(cs_path)
        if not sizes:
            result.status = "FAIL"
            result.message = f"No chrom.sizes for {species}"
            result.details.append(f"{species}: empty/missing {cs_path}")
            continue

        fmt = detect_file_format(path)
        rows = iter_bed_rows(path) if fmt == "bed" else iter_tsv_coords(path)
        n_file = 0
        for chrom, start, end in rows:
            n_file += 1
            total_rows += 1
            if chrom not in sizes:
                bad_chroms[f"{path.name}:{chrom}"] += 1
            elif start < 0 or end > sizes[chrom] or start >= end:
                oob += 1
        result.details.append(f"{path.relative_to(REPO)}: {n_file:,} intervals checked ({species})")

    if bad_chroms:
        result.status = "FAIL"
        result.message = f"Unregistered chromosomes ({len(bad_chroms)} unique)"
        for k, v in sorted(bad_chroms.items(), key=lambda x: -x[1])[:20]:
            result.details.append(f"  {k}: {v} rows")
    if oob:
        result.status = "FAIL"
        result.message = f"Out-of-bounds coordinates: {oob}"
    if missing_registry:
        result.details.append(f"Could not infer species for: {missing_registry}")

    result.details.insert(0, f"Total intervals checked: {total_rows:,}")
    return result


def check_splits() -> CheckResult:
    result = CheckResult("split", "SKIP", "splits.tsv not present")
    if not SPLITS.is_file():
        return result

    og_splits: Dict[str, Set[str]] = defaultdict(set)
    conflicts: List[str] = []
    with SPLITS.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            og = row.get("og_id", "").strip()
            split = row.get("split", "").strip()
            modality = row.get("modality", "").strip()
            # NA = no orthogroup; fallback locus_hash splits are allowed to differ
            if not og or og.upper() == "NA" or not split:
                continue
            # Cross-modality: same og_id must share one split (ignore modality in key)
            og_splits[og].add(split)
    for key, splits in og_splits.items():
        if len(splits) > 1:
            conflicts.append(f"{key}: {sorted(splits)}")

    if conflicts:
        result.status = "FAIL"
        result.message = f"og_id split conflicts: {len(conflicts)}"
        result.details = conflicts[:50]
    else:
        result.status = "PASS"
        result.message = f"Consistent splits across modalities ({len(og_splits)} og keys)"
    return result


def check_covariates(paths: Sequence[Path]) -> CheckResult:
    result = CheckResult(
        "covariate_completeness",
        "PASS",
        "Eval rows carry §6.2 schema",
    )
    eval_files = [
        p
        for p in paths
        if p.is_file()
        and "eval" in p.name.lower()
        and (p.name.endswith(".tsv") or p.name.endswith(".tsv.gz"))
    ]
    if not eval_files:
        result.status = "SKIP"
        result.message = "No eval manifest files found to check"
        return result

    any_missing_te = False
    for path in eval_files:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            cols = set(reader.fieldnames or [])
            missing = [c for c in EVAL_REQUIRED_COLS if c not in cols]
            soft_missing = [c for c in TE_SOFT_COLS if c not in cols]
            if missing:
                hard = [c for c in missing if c not in TE_SOFT_COLS]
                if hard:
                    result.status = "FAIL"
                    result.details.append(f"{path.name}: missing required {hard}")
                if soft_missing:
                    any_missing_te = True
                    result.details.append(
                        f"{path.name}: SOFT missing TE fields {soft_missing} (expected until TE wired)"
                    )
            else:
                result.details.append(f"{path.name}: all §6.2 columns present")

    if any_missing_te and result.status != "FAIL":
        result.status = "SOFT_FAIL"
        result.message = "TE covariates (repeat_overlap_frac, repeat_family) not yet wired"

    return result


def check_scrambled_self_test(n: int = 5000, seed: int = 42) -> CheckResult:
    """Harness self-test: shuffled labels must destroy association (MCC ≈ 0)."""
    import random

    rng = random.Random(seed)
    labels = [1] * (n // 2) + [0] * (n - n // 2)
    preds = labels[:]  # perfect predictor
    # MCC of perfect
    def mcc(y, p):
        tp = sum(1 for a, b in zip(y, p) if a == 1 and b == 1)
        tn = sum(1 for a, b in zip(y, p) if a == 0 and b == 0)
        fp = sum(1 for a, b in zip(y, p) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(y, p) if a == 1 and b == 0)
        den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        return 0.0 if den == 0 else (tp * tn - fp * fn) / den

    m_perfect = mcc(labels, preds)
    scrambled = labels[:]
    rng.shuffle(scrambled)
    m_scr = mcc(labels, scrambled)
    details = [f"MCC_perfect={m_perfect:.3f}", f"MCC_scrambled={m_scr:.3f}", f"n={n}"]
    # Pass if scrambled |MCC| < 0.05 and perfect ≈ 1
    if m_perfect > 0.99 and abs(m_scr) < 0.05:
        return CheckResult("scrambled_self_test", "PASS", "Scrambled labels destroy signal as expected", details)
    return CheckResult(
        "scrambled_self_test",
        "FAIL",
        f"Unexpected MCC (perfect={m_perfect:.3f}, scrambled={m_scr:.3f})",
        details,
    )


def write_log(results: List[CheckResult], paths: Sequence[Path]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 6 checkers",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Required §6.2 eval columns",
        "",
        "Every eval row must include:",
        "",
        "```",
        ", ".join(EVAL_REQUIRED_COLS),
        "```",
        "",
        f"**TE fields** (`repeat_overlap_frac`, `repeat_family`): soft-fail until repeat "
        "annotation pipeline is wired.",
        "",
        "## Checker results",
        "",
    ]
    for r in results:
        lines.append(f"### {r.name}: **{r.status}**")
        lines.append("")
        lines.append(r.message)
        lines.append("")
        for d in r.details:
            lines.append(f"- {d}")
        lines.append("")

    lines += [
        "## Files checked",
        "",
    ]
    for p in paths:
        status = "OK" if p.is_file() else "MISSING"
        lines.append(f"- `{p.relative_to(REPO)}` — {status}")

    lines += [
        "",
        "## CLI",
        "",
        "```bash",
        "python scripts/phase6_checkers.py check-assembly <beds/tsvs...>",
        "python scripts/phase6_checkers.py check-splits",
        "python scripts/phase6_checkers.py check-covariates <eval.tsv...>",
        "python scripts/phase6_checkers.py run-default  # Ath/Cru TF + ACR + methyl eval",
        "```",
        "",
    ]
    LOG.write_text("\n".join(lines) + "\n")


def cmd_run_default() -> int:
    registry = load_assembly_registry()
    paths = DEFAULT_CHECK_PATHS
    results = [
        check_assembly(paths, registry),
        check_splits(),
        check_covariates(paths),
        check_scrambled_self_test(),
    ]
    write_log(results, paths)
    for r in results:
        print(f"{r.name}: {r.status} — {r.message}")
    exit_code = 0
    for r in results:
        if r.status == "FAIL":
            exit_code = 1
    return exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6 checkers")
    sub = parser.add_subparsers(dest="cmd")

    p_asm = sub.add_parser("check-assembly", help="Verify coordinates on registered assemblies")
    p_asm.add_argument("paths", nargs="+", type=Path)

    sub.add_parser("check-splits", help="Verify og_id split consistency")

    p_cov = sub.add_parser("check-covariates", help="Verify §6.2 eval schema")
    p_cov.add_argument("paths", nargs="+", type=Path)

    sub.add_parser("run-default", help="Run default checker suite on Ath/Cru artifacts")

    args = parser.parse_args(argv)
    registry = load_assembly_registry()

    if args.cmd == "check-assembly":
        paths = [Path(p) if p.is_absolute() else REPO / p for p in args.paths]
        r = check_assembly(paths, registry)
        print(f"{r.status}: {r.message}")
        for d in r.details:
            print(f"  {d}")
        return 1 if r.status == "FAIL" else 0

    if args.cmd == "check-splits":
        r = check_splits()
        print(f"{r.status}: {r.message}")
        return 1 if r.status == "FAIL" else 0

    if args.cmd == "check-covariates":
        paths = [Path(p) if p.is_absolute() else REPO / p for p in args.paths]
        r = check_covariates(paths)
        print(f"{r.status}: {r.message}")
        for d in r.details:
            print(f"  {d}")
        return 1 if r.status == "FAIL" else 0

    if args.cmd == "run-default" or args.cmd is None:
        return cmd_run_default()

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
