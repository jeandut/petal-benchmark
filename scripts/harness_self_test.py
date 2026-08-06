#!/usr/bin/env python3
"""Harness self-test entrypoint — delegates to eval_harness/self_test.py."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Harness self-test (Phase 6 gate)")
    parser.add_argument("--manifest", type=Path, help="Real §6.2 eval manifest")
    parser.add_argument("--synthetic", action="store_true", help="Synthetic controls only")
    parser.add_argument("--real", action="store_true", help="Alias for --manifest on Ath manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=2000)
    args = parser.parse_args()

    manifest = args.manifest
    if args.real and manifest is None:
        manifest = REPO / "data/processed/eval/Ath_TF_AT1G19210_manifest.tsv.gz"

    cmd = [sys.executable, str(REPO / "scripts/eval_harness/self_test.py"), "--seed", str(args.seed)]
    if manifest and manifest.is_file():
        cmd.extend(["--manifest", str(manifest)])
    else:
        cmd.extend(["--synthetic", "--n", str(args.n)])

    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
