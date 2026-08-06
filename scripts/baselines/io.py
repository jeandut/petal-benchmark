#!/usr/bin/env python3
"""Shared I/O for baseline ladder: load windows, assign splits, write scores."""
from __future__ import annotations

import csv
import gzip
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCORE_COLUMNS = ["window_id", "chrom", "start", "end", "label", "score", "model"]


@dataclass
class WindowRecord:
    window_id: str
    label: int
    sequence: Optional[str] = None
    chrom: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    strand: str = "+"
    split: str = "unassigned"
    source: str = ""
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def has_coords(self) -> bool:
        return bool(self.chrom and self.start is not None and self.end is not None)

    def gc_fraction(self) -> float:
        if not self.sequence:
            return 0.0
        seq = self.sequence.upper()
        acgt = [b for b in seq if b in "ACGT"]
        if not acgt:
            return 0.0
        return sum(1 for b in acgt if b in "GC") / len(acgt)


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return path.open("r")


def load_sequence_csv(path: Path, prefix: str = "") -> List[WindowRecord]:
    df = pd.read_csv(path)
    if "sequence" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path}: expected columns sequence,label")
    records: List[WindowRecord] = []
    stem = prefix or path.stem
    for i, row in df.iterrows():
        wid = str(row["window_id"]) if "window_id" in df.columns else f"{stem}_{i}"
        chrom = str(row["chrom"]) if "chrom" in df.columns else None
        start = int(row["start"]) if "start" in df.columns and pd.notna(row.get("start")) else None
        end = int(row["end"]) if "end" in df.columns and pd.notna(row.get("end")) else None
        records.append(
            WindowRecord(
                window_id=wid,
                label=int(row["label"]),
                sequence=str(row["sequence"]),
                chrom=chrom,
                start=start,
                end=end,
                source=str(path.name),
            )
        )
    return records


def load_bed_tsv(path: Path, prefix: str = "") -> List[WindowRecord]:
    """Load BED/TSV with chrom,start,end,label (+ optional window_id, sequence)."""
    records: List[WindowRecord] = []
    stem = prefix or path.stem
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        has_header = reader.fieldnames and any(
            h.lower() in ("chrom", "peak_chr", "label", "window_id", "start", "end")
            for h in reader.fieldnames
        )
        if reader.fieldnames is None or not has_header:
            fh.seek(0)
            for i, line in enumerate(fh):
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                chrom, start, end = parts[0], int(parts[1]), int(parts[2])
                if len(parts) >= 5 and parts[4].lstrip("-").isdigit():
                    label = int(parts[4])
                    wid = parts[3]
                else:
                    label = int(parts[3])
                    wid = parts[4] if len(parts) > 4 else f"{stem}_{i}"
                records.append(
                    WindowRecord(
                        window_id=wid,
                        label=label,
                        chrom=chrom,
                        start=start,
                        end=end,
                        source=str(path.name),
                    )
                )
            return records
        cols = {c.lower(): c for c in reader.fieldnames}
        for i, row in enumerate(reader):
            chrom = row.get(cols.get("chrom", "chrom"), row.get(cols.get("peak_chr", "peak_chr"), ""))
            start = row.get(cols.get("start", "start"), row.get(cols.get("peak_start", "peak_start")))
            end = row.get(cols.get("end", "end"), row.get(cols.get("peak_end", "peak_end")))
            label = row.get(cols.get("label", "label"))
            if chrom is None or start is None or end is None or label is None:
                continue
            wid = row.get(cols.get("window_id", "window_id"), f"{stem}_{i}")
            seq = row.get(cols.get("sequence", "sequence"))
            records.append(
                WindowRecord(
                    window_id=str(wid),
                    label=int(label),
                    chrom=str(chrom),
                    start=int(start),
                    end=int(end),
                    sequence=str(seq) if seq else None,
                    source=str(path.name),
                )
            )
    return records


def load_windows(path: Path, prefix: str = "") -> List[WindowRecord]:
    path = Path(path)
    if path.suffix == ".csv" or path.name.endswith(".csv"):
        return load_sequence_csv(path, prefix=prefix)
    return load_bed_tsv(path, prefix=prefix)


EVAL_WINDOWS = {
    "AT1G19210": REPO / "data/processed/eval/Ath_TF_AT1G19210_windows.bed",
}


def load_eval_windows_bed(path: Path, assembly_fa: Optional[Path] = None) -> List[WindowRecord]:
    """Load eval windows BED (chrom,start,end,window_id,label) with optional sequences."""
    records = load_bed_tsv(path)
    if assembly_fa and assembly_fa.is_file() and shutil.which("bedtools"):
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory(prefix="eval_windows_") as tmp:
            out_fa = Path(tmp) / "seq.fa"
            subprocess.run(
                ["bedtools", "getfasta", "-fi", str(assembly_fa), "-bed", str(path), "-fo", str(out_fa), "-name"],
                check=True,
                capture_output=True,
            )
            seq_map: Dict[str, str] = {}
            name: Optional[str] = None
            parts: List[str] = []
            with out_fa.open() as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith(">"):
                        if name:
                            seq_map[name] = "".join(parts).upper()
                        raw_name = line[1:].split()[0]
                        name = raw_name.split("::")[0]
                        parts = []
                    else:
                        parts.append(line)
                if name:
                    seq_map[name] = "".join(parts).upper()
            for rec in records:
                if rec.window_id in seq_map:
                    rec.sequence = seq_map[rec.window_id]
    return records


def enrich_peak_metadata(records: List[WindowRecord], gene_id: str) -> None:
    """Attach peak coordinates to positive eval windows for TE covariate lookup."""
    peaks_path = REPO / "data/processed/tf_binding/Ath_peaks_normalized.tsv.gz"
    if not peaks_path.is_file():
        return
    peaks: List[dict] = []
    with gzip.open(peaks_path, "rt") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("gene", "") == gene_id:
                peaks.append(row)
    for rec in records:
        if not rec.window_id.startswith(f"{gene_id}_pos_"):
            continue
        try:
            idx = int(rec.window_id.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if idx < len(peaks):
            row = peaks[idx]
            rec.extra = {
                "peak_chr": row["peak_chr"],
                "peak_start": row["peak_start"],
                "peak_end": row["peak_end"],
            }


def load_ath_eval_windows(og_id: str = "AT1G19210") -> List[WindowRecord]:
    path = EVAL_WINDOWS.get(og_id)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Eval windows BED missing for {og_id}: {path}")
    assembly = REPO / "data/ref/assemblies/Ath/Ath.fa"
    records = load_eval_windows_bed(path, assembly_fa=assembly)
    enrich_peak_metadata(records, og_id)
    return records


def load_combo_dataset(combo_dir: Path, combo_name: str) -> List[WindowRecord]:
    """Load all sequence CSVs under a combo directory (baumgart bins)."""
    combo_dir = Path(combo_dir)
    records: List[WindowRecord] = []
    for csv_path in sorted(combo_dir.glob("*.csv")):
        bin_tag = csv_path.stem.replace(f"{combo_name}_", "").replace("_dataset", "")
        prefix = f"{combo_name}_{bin_tag}"
        records.extend(load_sequence_csv(csv_path, prefix=prefix))
    if not records:
        raise FileNotFoundError(f"No CSV windows found in {combo_dir}")
    return records


def assign_splits(
    records: Sequence[WindowRecord],
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> List[WindowRecord]:
    """Stratified 70/15/15 train/val/test; mutates split field in place."""
    if not records:
        return list(records)
    labels = [r.label for r in records]
    indices = list(range(len(records)))
    test_frac = 1.0 - train_frac - val_frac
    idx_temp, idx_test = train_test_split(
        indices, test_size=test_frac, random_state=seed, stratify=labels
    )
    labels_temp = [labels[i] for i in idx_temp]
    rel_val = val_frac / max(1e-9, (train_frac + val_frac))
    idx_train, idx_val = train_test_split(
        idx_temp, test_size=rel_val, random_state=seed, stratify=labels_temp
    )
    split_map = {}
    for i in idx_train:
        split_map[i] = "train"
    for i in idx_val:
        split_map[i] = "val"
    for i in idx_test:
        split_map[i] = "test"
    out: List[WindowRecord] = []
    for i, rec in enumerate(records):
        rec.split = split_map.get(i, "test")
        out.append(rec)
    return out


def train_indices(records: Sequence[WindowRecord]) -> List[int]:
    return [i for i, r in enumerate(records) if r.split == "train"]


def write_scores(
    path: Path,
    records: Sequence[WindowRecord],
    scores: Sequence[float],
    model: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_COLUMNS, delimiter="\t")
        writer.writeheader()
        for rec, score in zip(records, scores):
            writer.writerow(
                {
                    "window_id": rec.window_id,
                    "chrom": rec.chrom or ".",
                    "start": rec.start if rec.start is not None else ".",
                    "end": rec.end if rec.end is not None else ".",
                    "label": rec.label,
                    "score": f"{float(score):.6f}",
                    "model": model,
                }
            )


def read_scores(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")
