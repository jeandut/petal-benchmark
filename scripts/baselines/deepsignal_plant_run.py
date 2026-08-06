#!/usr/bin/env python3
"""DeepSignal-Plant supervised comparator for Ath Nanopore methylation.

DeepSignal-Plant predicts DNA methylation from Oxford Nanopore raw signal
(FAST5/POD5 + Tombo/Dorado correction), NOT from sequence windows. It is not
applicable to the §5.4 gene-body methylation sequence-window task without
Nanopore reads.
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

from scripts.baselines.io import REPO, WindowRecord, write_scores

MODEL_NAME = "deepsignal_plant"
DEEPSIGNAL_PY = REPO / ".venvs" / "deepsignal_plant" / "bin" / "python"
DEEPSIGNAL_CLI = REPO / ".venvs" / "deepsignal_plant" / "bin" / "deepsignal_plant"

NANOPORE_SEARCH_DIRS = [
    REPO / "data/raw",
    REPO / "data/processed",
]


def check_install() -> Tuple[bool, str]:
    py = DEEPSIGNAL_PY if DEEPSIGNAL_PY.is_file() else Path(sys.executable)
    try:
        subprocess.run(
            [str(py), "-c", "import deepsignal_plant; print(deepsignal_plant.__file__)"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return False, (
            "deepsignal_plant not importable. Install: "
            "module load python/3.10.12-gcc-11.4.0 && "
            "python3 -m venv .venvs/deepsignal_plant && "
            ".venvs/deepsignal_plant/bin/pip install deepsignal-plant"
        ) + f" ({exc})"
    cli = DEEPSIGNAL_CLI if DEEPSIGNAL_CLI.is_file() else shutil.which("deepsignal_plant")
    if not cli:
        return False, "deepsignal_plant CLI not found"
    try:
        subprocess.run([str(cli), "-h"], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        return False, f"deepsignal_plant -h failed: {exc}"
    return True, ""


def find_nanopore_reads(search_dirs: Sequence[Path], max_depth: int = 4) -> List[Path]:
    hits: List[Path] = []
    patterns = ("*.fast5", "*.pod5", "*.fq", "*.fastq", "*.fq.gz", "*.fastq.gz")
    for root in search_dirs:
        if not root.is_dir():
            continue
        for pat in patterns:
            for p in root.glob(pat):
                if p.is_file():
                    hits.append(p)
            if hits:
                return hits
            # shallow recursive search only under known roots
            for sub in root.iterdir():
                if not sub.is_dir():
                    continue
                for pat in patterns:
                    hits.extend(sub.glob(pat))
                if hits:
                    return hits[:5]
    return hits


def nanopore_block_reason() -> str:
    reads = find_nanopore_reads(NANOPORE_SEARCH_DIRS)
    if reads:
        return ""
    return (
        "BLOCKED — DeepSignal-Plant requires Nanopore signal; "
        "no Ath FAST5/POD5 in repo; not applicable to sequence-window gbM task "
        "without that input."
    )


def run(
    records: List[WindowRecord],
    out_path: Path,
    fast5_dir: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    ok, msg = check_install()
    if not ok:
        return None, msg

    block = nanopore_block_reason()
    if block:
        return None, block

    if fast5_dir is None or not fast5_dir.is_dir():
        return None, "BLOCKED — provide --fast5-dir with Tombo/Dorado-corrected FAST5/POD5"
    if model_path is None or not model_path.is_file():
        return None, "BLOCKED — provide --model-path with trained DeepSignal-Plant checkpoint"

    return None, (
        "BLOCKED — Nanopore reads found but full call_mods pipeline not wired here; "
        "use deepsignal_plant call_mods on GPU with BAM + corrected FAST5."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSignal-Plant Ath methylation comparator")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fast5-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()

    result, msg = run([], args.out, fast5_dir=args.fast5_dir, model_path=args.model_path)
    print(msg, file=sys.stderr)
    return 2 if result is None else 0


if __name__ == "__main__":
    raise SystemExit(main())
