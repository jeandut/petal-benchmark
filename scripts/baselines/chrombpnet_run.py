#!/usr/bin/env python3
"""ChromBPNet (kundajelab) supervised comparator for Ath ATAC accessibility.

ChromBPNet proper requires peaks, aligned BAM/fragments, genome FASTA, and a
trained bias model before accessibility model training with bias correction.
This wrapper documents inputs and emits standard score TSV when a trained model
and prediction bigWig/score file are available.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.baselines.io import (
    REPO,
    WindowRecord,
    assign_splits,
    load_ath_eval_windows,
    write_scores,
)

MODEL_NAME = "chrombpnet"
CHROMBPNET_PY = REPO / ".venvs" / "chrombpnet" / "bin" / "python"
CHROMBPNET_CLI = REPO / ".venvs" / "chrombpnet" / "bin" / "chrombpnet"

# Known Ath ATAC assets in this repo (peaks/bigWig only — no BAM)
DEFAULT_PEAKS = REPO / "data/processed/atac/Ath_GSE128434_ACRs.bed.gz"
DEFAULT_GENOME = REPO / "data/ref/assemblies/Ath/Ath.fa"
DEFAULT_CHROMSIZES = REPO / "data/ref/assemblies/Ath/Ath.chrom.sizes"
DEFAULT_BIGWIG_DIR = REPO / "data/processed/atac/bigwig"
DEFAULT_BAM_DIR = REPO / "data/raw/GSE128434"
DEFAULT_BIAS_MODEL = REPO / "model_outputs/baselines/chrombpnet/bias_model"


def check_install() -> Tuple[bool, str]:
    if CHROMBPNET_PY.is_file():
        py = CHROMBPNET_PY
    else:
        py = Path(sys.executable)
    try:
        subprocess.run(
            [str(py), "-c", "import chrombpnet; print(chrombpnet.__file__)"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return False, (
            "chrombpnet not importable. Install: "
            "module load python/3.10.12-gcc-11.4.0 && "
            "python3 -m venv .venvs/chrombpnet && "
            ".venvs/chrombpnet/bin/pip install chrombpnet"
        ) + f" ({exc})"
    cli = CHROMBPNET_CLI if CHROMBPNET_CLI.is_file() else shutil.which("chrombpnet")
    if not cli:
        return False, "chrombpnet CLI not found on PATH"
    try:
        subprocess.run([str(cli), "-h"], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        return False, f"chrombpnet -h failed: {exc}"
    return True, ""


def find_ath_bam(search_dirs: Sequence[Path]) -> Optional[Path]:
    for root in search_dirs:
        if not root.is_dir():
            continue
        for ext in ("*.bam", "*.cram"):
            hits = sorted(root.glob(ext))
            if hits:
                return hits[0]
    return None


def required_inputs_report(
    peaks: Path,
    genome: Path,
    bam: Optional[Path],
    bias_model: Path,
) -> str:
    missing: List[str] = []
    if not peaks.is_file():
        missing.append(f"peaks BED ({peaks})")
    if not genome.is_file():
        missing.append(f"genome FASTA ({genome})")
    if bam is None:
        missing.append(
            "Ath ATAC BAM/fragment alignments (GSE128434_RAW.tar here has bigWig only; "
            "no .bam under data/raw/GSE128434 or data/processed/atac/)"
        )
    if not bias_model.is_dir():
        missing.append(f"trained bias model directory ({bias_model})")
    if missing:
        return "BLOCKED — ChromBPNet proper needs: " + "; ".join(missing)
    return ""


def run(
    records: List[WindowRecord],
    out_path: Path,
    peaks: Optional[Path] = None,
    genome: Optional[Path] = None,
    bam: Optional[Path] = None,
    bias_model: Optional[Path] = None,
    pred_bw: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    """Score eval windows from ChromBPNet predictions when all inputs exist."""
    ok, msg = check_install()
    if not ok:
        return None, msg

    peaks = peaks or DEFAULT_PEAKS
    genome = genome or DEFAULT_GENOME
    bias_model = bias_model or DEFAULT_BIAS_MODEL
    bam = bam or find_ath_bam([DEFAULT_BAM_DIR, REPO / "data/processed/atac"])

    block = required_inputs_report(peaks, genome, bam, bias_model)
    if block:
        return None, block

    if pred_bw is None or not pred_bw.is_file():
        return None, (
            "BLOCKED — BAM and bias model paths resolved, but no trained ChromBPNet "
            f"prediction bigWig at {pred_bw}. Run chrombpnet pipeline on GPU first."
        )

    try:
        import pyBigWig  # type: ignore
    except ImportError:
        return None, "BLOCKED — pyBigWig required to read ChromBPNet pred_bw"

    scores: List[float] = []
    bw = pyBigWig.open(str(pred_bw))
    for rec in records:
        if not rec.has_coords:
            return None, f"{rec.window_id}: ChromBPNet scoring needs chrom/start/end"
        vals = bw.values(str(rec.chrom), int(rec.start), int(rec.end))
        vals = [v for v in vals if v is not None]
        scores.append(float(sum(vals) / len(vals)) if vals else 0.0)
    bw.close()
    write_scores(out_path, records, scores, MODEL_NAME)
    return out_path, ""


def main() -> int:
    parser = argparse.ArgumentParser(description="ChromBPNet Ath ATAC comparator")
    parser.add_argument("--eval-og", type=str, default="AT1G19210", help="unused; eval uses ATAC windows")
    parser.add_argument("--atac-eval-bed", type=Path, default=REPO / "data/processed/atac/eval")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--peaks", type=Path, default=DEFAULT_PEAKS)
    parser.add_argument("--genome", type=Path, default=DEFAULT_GENOME)
    parser.add_argument("--bam", type=Path, default=None)
    parser.add_argument("--bias-model", type=Path, default=DEFAULT_BIAS_MODEL)
    parser.add_argument("--pred-bw", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Placeholder eval windows until dedicated ATAC eval BED is wired
    try:
        records = assign_splits(load_ath_eval_windows("AT1G19210"), seed=args.seed)
    except FileNotFoundError:
        records = []

    result, msg = run(
        records,
        args.out,
        peaks=args.peaks,
        genome=args.genome,
        bam=args.bam,
        bias_model=args.bias_model,
        pred_bw=args.pred_bw,
    )
    if result is None:
        print(msg, file=sys.stderr)
        return 2
    print(f"Wrote {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
