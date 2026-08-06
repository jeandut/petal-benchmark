#!/usr/bin/env python3
"""End-to-end Ath baseline ladder smoke test (five rungs)."""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.baselines import gc_logit, gkmsvm_run, kmer6_linear, phylop_score, pwm_fimo
from scripts.baselines.io import REPO as IO_REPO, assign_splits, load_ath_eval_windows, load_combo_dataset
from scripts.eval_harness.metrics import evaluate_scores
from scripts.eval_harness.schema_writer import build_ath_tf_manifest
from scripts.eval_harness.settings import setting_for_model

LOG_PATH = IO_REPO / "data/logs/ath_ladder_smoke.md"
OUT_DIR = IO_REPO / "model_outputs/baselines/ath_smoke"


def run_baseline(
    name: str,
    records,
    out_path: Path,
    seed: int,
    coord_records=None,
) -> Tuple[str, Dict[str, float], str]:
    active = coord_records if name in ("gkmsvm", "phylop") and coord_records else records
    try:
        if name == "gc_logit":
            gc_logit.run(records, out_path, seed=seed)
            status = "PASS"
        elif name == "kmer6_linear":
            kmer6_linear.run(records, out_path, seed=seed)
            status = "PASS"
        elif name == "gkmsvm":
            result, msg = gkmsvm_run.run(active, out_path, seed=seed)
            if result is None:
                return "BLOCKED", {}, msg
            status = "PASS"
        elif name == "phylop":
            result, msg = phylop_score.run(active, out_path)
            if result is None:
                return ("SKIP" if msg.startswith("SKIP") else "BLOCKED"), {}, msg
            status = "PASS"
        elif name == "pwm_fimo":
            _, msg = pwm_fimo.run(records, out_path)
            status = "PASS"
        else:
            return "FAIL", {}, f"unknown baseline {name}"

        import pandas as pd

        df = pd.read_csv(out_path, sep="\t")
        labels = df["label"].astype(int).tolist()
        scores = df["score"].astype(float).tolist()
        metrics = evaluate_scores(labels, scores)
        note = ""
        if name in ("gkmsvm", "phylop") and coord_records is not None:
            note = f"n={len(active)} eval windows"
        return status, metrics, note
    except Exception as exc:
        return "FAIL", {}, str(exc)


def write_log(rows: List[dict]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Ath baseline ladder smoke",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "| baseline | status | setting | MCC | AUPRC | note |",
        "|----------|--------|---------|-----|-------|------|",
    ]
    for r in rows:
        mcc = r.get("mcc", "")
        auprc = r.get("auprc", "")
        lines.append(
            f"| {r['name']} | {r['status']} | {r['setting']} | "
            f"{mcc if mcc != '' else '—'} | {auprc if auprc != '' else '—'} | {r.get('note', '')} |"
        )
    lines.append("")
    LOG_PATH.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ath baseline ladder smoke")
    parser.add_argument("--combo", default="Ath_AT1G19210")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    combo_dir = REPO / "training_runs/combo_datasets" / args.combo
    records = assign_splits(load_combo_dataset(combo_dir, args.combo), seed=args.seed)
    og_id = args.combo.split("_", 1)[-1] if "_" in args.combo else args.combo
    coord_records = None
    try:
        coord_records = assign_splits(load_ath_eval_windows(og_id), seed=args.seed)
    except FileNotFoundError:
        coord_records = None
    manifest_records = coord_records if coord_records else records
    manifest_path = build_ath_tf_manifest(manifest_records, og_id=og_id)
    print(f"Wrote manifest {manifest_path}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    baselines = [
        "gc_logit",
        "kmer6_linear",
        "gkmsvm",
        "phylop",
        "pwm_fimo",
    ]
    rows: List[dict] = []
    exit_code = 0
    for name in baselines:
        out_path = OUT_DIR / f"{args.combo}_{name}.tsv"
        status, metrics, note = run_baseline(name, records, out_path, args.seed, coord_records=coord_records)
        setting = setting_for_model(name)
        row = {
            "name": name,
            "status": status,
            "setting": setting,
            "note": note,
            **{k: round(v, 4) for k, v in metrics.items()},
        }
        rows.append(row)
        print(f"{name}: {status} setting={setting} {metrics} {note}")
        if status in ("FAIL", "BLOCKED") and name not in ("gkmsvm", "phylop"):
            exit_code = 1

    write_log(rows)
    print(f"Wrote {LOG_PATH}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
