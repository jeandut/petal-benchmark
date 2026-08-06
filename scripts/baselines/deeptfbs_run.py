#!/usr/bin/env python3
"""deepTFBS supervised comparator for Ath TF binding (modality-specific).

Uses published deepTFBS (https://github.com/cma2015/deepTFBS) with Ath chr4-held-out
split in tools/deepTFBS/data_split/. Requires 1000 bp input windows and per-TF
checkpoint weights from the malab/deeptfbs Docker image (not shipped in GitHub).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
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
    load_combo_dataset,
    write_scores,
)

MODEL_NAME = "deeptfbs"
DEEPTFBS_ROOT = REPO / "tools" / "deepTFBS"
DEEPTFBS_PY = REPO / ".venvs" / "deeptfbs" / "bin" / "python"
DEEPTFBS_CLI = DEEPTFBS_ROOT / "deepTFBS.py"
WINDOW_LEN = 1000
DEFAULT_WEIGHTS_DIR = REPO / "model_outputs" / "baselines" / "deeptfbs" / "checkpoints"


def _python() -> Path:
    if DEEPTFBS_PY.is_file():
        return DEEPTFBS_PY
    return Path(sys.executable)


def check_install() -> Tuple[bool, str]:
    if not DEEPTFBS_ROOT.is_dir():
        return False, f"deepTFBS repo missing at {DEEPTFBS_ROOT}"
    if not DEEPTFBS_CLI.is_file():
        return False, f"deepTFBS CLI missing at {DEEPTFBS_CLI}"
    try:
        subprocess.run(
            [str(_python()), str(DEEPTFBS_CLI), "-h"],
            check=True,
            capture_output=True,
            text=True,
            cwd=DEEPTFBS_ROOT,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return False, f"deepTFBS CLI failed: {exc}"
    try:
        subprocess.run(
            [str(_python()), "-c", "import tensorflow as tf; print(tf.__version__)"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return False, (
            "TensorFlow import failed in .venvs/deeptfbs "
            "(need tensorflow==2.8.0, numpy==1.23.4, protobuf==3.20.3): "
            f"{exc}"
        )
    return True, ""


def _load_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    name: Optional[str] = None
    parts: List[str] = []
    with path.open() as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(parts)
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line.strip())
        if name:
            seqs[name] = "".join(parts)
    return seqs


def expand_to_1kb(records: Sequence[WindowRecord], assembly_fa: Path) -> List[WindowRecord]:
    """Center-expand genomic windows to 1000 bp for deepTFBS one-hot encoding."""
    if not assembly_fa.is_file():
        raise FileNotFoundError(f"Assembly FASTA missing: {assembly_fa}")
    seqs = _load_fasta(assembly_fa)
    out: List[WindowRecord] = []
    for rec in records:
        if not rec.has_coords:
            raise ValueError(f"{rec.window_id}: deepTFBS requires chrom/start/end")
        chrom = rec.chrom or ""
        if chrom not in seqs:
            raise KeyError(f"chrom {chrom} not in {assembly_fa}")
        mid = (int(rec.start) + int(rec.end)) // 2
        start = max(0, mid - WINDOW_LEN // 2)
        seq = seqs[chrom][start : start + WINDOW_LEN]
        if len(seq) < WINDOW_LEN:
            seq = seq.ljust(WINDOW_LEN, "N")
        out.append(
            WindowRecord(
                window_id=rec.window_id,
                label=rec.label,
                sequence=seq,
                chrom=rec.chrom,
                start=rec.start,
                end=rec.end,
                split=rec.split,
                source=rec.source,
                extra=dict(rec.extra),
            )
        )
    return out


def write_fasta(path: Path, records: Sequence[WindowRecord]) -> None:
    with path.open("w") as fh:
        for rec in records:
            fh.write(f">{rec.window_id}\n{rec.sequence or ''}\n")


def find_tf_weights(weights_dir: Path, tf_name: str) -> Tuple[Optional[Path], str]:
    """Locate {TF}_best_model.hdf5 and optional pretrain checkpoint."""
    if not weights_dir.is_dir():
        return None, (
            f"No checkpoint dir {weights_dir}. "
            "Extract per-TF weights from malab/deeptfbs Docker image "
            "(docker pull malab/deeptfbs; not available on this login node)."
        )
    best = weights_dir / f"{tf_name}_best_model.hdf5"
    if not best.is_file():
        return None, f"Missing {best.name} under {weights_dir}"
    return best, ""


def run_predict(
    npz_path: Path,
    tf_name: str,
    weights_dir: Path,
    out_scores: Path,
    pretrain_model: Optional[Path] = None,
) -> None:
    best, msg = find_tf_weights(weights_dir, tf_name)
    if best is None:
        raise FileNotFoundError(msg)
    cmd = [
        str(_python()),
        str(DEEPTFBS_CLI),
        "predict",
        "-i",
        str(npz_path),
        "-tf",
        tf_name,
        "-d",
        str(weights_dir),
        "-o",
        str(out_scores),
    ]
    if pretrain_model is not None:
        cmd.extend(["-pm", str(pretrain_model)])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(DEEPTFBS_ROOT)
    subprocess.run(cmd, check=True, cwd=DEEPTFBS_ROOT, env=env)


def run(
    records: List[WindowRecord],
    out_path: Path,
    tf_name: str = "AT1G19210",
    weights_dir: Optional[Path] = None,
    assembly_fa: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    """Encode windows and score with deepTFBS if checkpoints are present."""
    ok, msg = check_install()
    if not ok:
        return None, msg

    weights_dir = weights_dir or DEFAULT_WEIGHTS_DIR
    assembly_fa = assembly_fa or (REPO / "data/ref/assemblies/Ath/Ath.fa")

    try:
        expanded = expand_to_1kb(records, assembly_fa)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return None, str(exc)

    best, wmsg = find_tf_weights(weights_dir, tf_name)
    if best is None:
        return None, wmsg

    with tempfile.TemporaryDirectory(prefix="deeptfbs_") as tmp:
        tmpdir = Path(tmp)
        fa = tmpdir / "windows.fa"
        npz = tmpdir / "windows.npz"
        raw_scores = tmpdir / "raw_scores.txt"
        write_fasta(fa, expanded)
        subprocess.run(
            [
                str(_python()),
                str(DEEPTFBS_CLI),
                "data_process",
                "-i",
                str(fa),
                "-win",
                str(WINDOW_LEN),
                "-o",
                str(npz),
            ],
            check=True,
            cwd=DEEPTFBS_ROOT,
            env={**os.environ, "PYTHONPATH": str(DEEPTFBS_ROOT)},
        )
        run_predict(npz, tf_name, weights_dir, raw_scores)

        raw = [float(x) for x in raw_scores.read_text().split() if x.strip()]
        if len(raw) != len(expanded):
            return None, f"deepTFBS returned {len(raw)} scores for {len(expanded)} windows"
        write_scores(out_path, records, raw, MODEL_NAME)
    return out_path, ""


def main() -> int:
    parser = argparse.ArgumentParser(description="deepTFBS Ath TF binding comparator")
    parser.add_argument("--combo-dir", type=Path, help="baumgart combo CSV directory")
    parser.add_argument("--combo", type=str, default="Ath_AT1G19210")
    parser.add_argument("--eval-og", type=str, default="AT1G19210", help="Ath gene / TF id")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.combo_dir:
        records = assign_splits(load_combo_dataset(args.combo_dir, args.combo), seed=args.seed)
    else:
        records = assign_splits(load_ath_eval_windows(args.eval_og), seed=args.seed)

    result, msg = run(records, args.out, tf_name=args.eval_og, weights_dir=args.weights_dir)
    if result is None:
        print(f"BLOCKED: {msg}", file=sys.stderr)
        return 2
    print(f"Wrote {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
