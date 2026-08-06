#!/usr/bin/env python3
"""Fine-tune PlantCAD2 for PETAL c-score stratified TF-binding evaluation.

Sibling to scripts/02_colab_training.py. Keeps splits, negatives, metrics, and
the Exp A / Exp B protocol identical so PlantCAD2 can be compared to
Plant-DNABERT-BPE. Datasets are 512 bp; max_length defaults to 512 even though
PlantCAD2 supports longer context.
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("WANDB_MODE", "offline")

import numpy as np
import pandas as pd
import torch
import wandb
from accelerate.utils import DistributedType
from datasets import Dataset, concatenate_datasets
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.provenance import collect_provenance, write_run_sidecar

# Local safetensors conversion of the HF checkpoint (pytorch_model.bin alone
# cannot be loaded by transformers>=~4.50 on torch<2.6).
DEFAULT_MODEL = str(
    Path(__file__).resolve().parents[1]
    / "model_outputs"
    / "plantcad2"
    / "base_PlantCAD2-Small-l24-d0768"
)
DEFAULT_MODEL_LABEL = "PlantCAD2-Small"
HF_SOURCE_MODEL = "kuleshov-group/PlantCAD2-Small-l24-d0768"

logger = logging.getLogger(__name__)


def precision_to_flags(precision: str) -> Tuple[bool, bool]:
    """Map --precision to TrainingArguments bf16/fp16 flags."""
    if precision == "bf16":
        return True, False
    if precision == "fp16":
        return False, True
    if precision == "fp32":
        return False, False
    raise ValueError(f"Unknown precision: {precision}")


def numpy_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)


def expand_path(path: Path) -> Path:
    return Path(os.path.expanduser(str(path))).resolve()


PROVENANCE_COLS = ("git_sha", "data_version", "config_hash", "run_id")


def load_sequences(csv_path: Path) -> Tuple[List[str], List[int]]:
    df = pd.read_csv(csv_path)
    if "sequence" not in df.columns or "label" not in df.columns:
        raise ValueError("Input CSV must contain columns: sequence,label")
    sequences = df["sequence"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()
    return sequences, labels


def build_datasets(
    sequences: List[str],
    labels: List[int],
    val_size: float,
    test_size: float,
    seed: int,
) -> Tuple[Dataset, Dataset, Dataset]:
    X_temp, X_test, y_temp, y_test = train_test_split(
        sequences, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    rel_val = val_size / max(1e-9, (1.0 - test_size))
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=rel_val, random_state=seed, stratify=y_temp
    )
    train_ds = Dataset.from_dict({"text": X_train, "labels": y_train})
    val_ds = Dataset.from_dict({"text": X_val, "labels": y_val})
    test_ds = Dataset.from_dict({"text": X_test, "labels": y_test})
    return train_ds, val_ds, test_ds


def tokenize_dataset(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def _tok(batch: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
        # Caduceus forward() rejects token_type_ids.
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        )

    return dataset.map(_tok, batched=True, remove_columns=["text"])


def make_data_collator(tokenizer: AutoTokenizer):
    """Pad batches and drop keys Caduceus forward() does not accept."""
    base = DataCollatorWithPadding(tokenizer=tokenizer)

    def _collate(features):
        batch = base(features)
        batch.pop("token_type_ids", None)
        batch.pop("attention_mask", None)
        return batch

    return _collate


def binary_metrics_from_logits(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    nan_metrics = {
        "accuracy": float("nan"),
        "auprc": float("nan"),
        "f1": float("nan"),
        "mcc": float("nan"),
    }
    if not np.isfinite(logits).all():
        return dict(nan_metrics)
    if logits.ndim == 1 or logits.shape[1] == 1:
        probs_pos = 1.0 / (1.0 + np.exp(-logits.squeeze()))
    else:
        probs = numpy_softmax(logits)
        probs_pos = probs[:, 1]
    if not np.isfinite(probs_pos).all():
        return dict(nan_metrics)
    preds = (probs_pos >= 0.5).astype(int)
    try:
        mcc = float(matthews_corrcoef(labels, preds))
    except ValueError:
        mcc = float("nan")
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "auprc": float(average_precision_score(labels, probs_pos)),
        "f1": float(f1_score(labels, preds)),
        "mcc": mcc,
    }


def compute_metrics_fn(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    return binary_metrics_from_logits(logits, labels)


class WandbDynamicsCallback(TrainerCallback):
    """Log training dynamics to W&B (offline). §6.2 summary CSV is primary."""

    def __init__(self, trainer: "StableTrainer") -> None:
        self.trainer = trainer

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if logs is None or wandb.run is None:
            return
        payload = dict(logs)
        payload["nonfinite_loss_steps"] = self.trainer.nonfinite_loss_steps
        payload["nonfinite_grad_steps"] = self.trainer.nonfinite_grad_steps
        payload["skipped_nonfinite_steps"] = (
            self.trainer.nonfinite_loss_steps + self.trainer.nonfinite_grad_steps
        )
        wandb.log(payload, step=state.global_step)


class NonFiniteGuardCallback(TrainerCallback):
    """Zero non-finite gradients so optimizer.step does not propagate NaNs."""

    def __init__(self, trainer: "StableTrainer") -> None:
        self.trainer = trainer

    def on_pre_optimizer_step(self, args, state, control, **kwargs) -> None:
        model = self.trainer.model
        if not self.trainer._grads_are_finite(model):
            self.trainer.nonfinite_grad_steps += 1
            logger.warning(
                "Non-finite gradients before optimizer_step at global_step=%s — zeroing grad",
                state.global_step,
            )
            for param in model.parameters():
                if param.grad is not None:
                    param.grad = torch.zeros_like(param)


class StableTrainer(Trainer):
    """Skip optimizer steps when loss or gradients are non-finite."""

    def __init__(self, *args, stability_output: Path | None = None, **kwargs):
        self.stability_output = stability_output
        self.nonfinite_loss_steps = 0
        self.nonfinite_grad_steps = 0
        super().__init__(*args, **kwargs)
        self.add_callback(NonFiniteGuardCallback(self))

    def _grads_are_finite(self, model: torch.nn.Module) -> bool:
        for param in model.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                return False
        return True

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: Dict,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)
        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()

            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

            if not torch.isfinite(loss).all():
                self.nonfinite_loss_steps += 1
                logger.warning(
                    "Non-finite loss at global_step=%s — skipping backward",
                    self.state.global_step,
                )
                self.optimizer.zero_grad(set_to_none=True)
                return torch.zeros((), device=loss.device, dtype=loss.dtype)

            if self.args.n_gpu > 1:
                loss = loss.mean()

            if (
                not self.model_accepts_loss_kwargs or num_items_in_batch is None
            ) and self.compute_loss_func is None:
                loss = loss / self.current_gradient_accumulation_steps

            kwargs: Dict = {}
            if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs["scale_wrt_gas"] = False

            self.accelerator.backward(loss, **kwargs)

            if not self._grads_are_finite(model):
                self.nonfinite_grad_steps += 1
                logger.warning(
                    "Non-finite gradients at global_step=%s — zeroing grad",
                    self.state.global_step,
                )
                self.optimizer.zero_grad(set_to_none=True)
                return torch.zeros((), device=loss.device, dtype=loss.dtype)

            return loss.detach()

    def train(self, *args, **kwargs):
        output = super().train(*args, **kwargs)
        self._write_stability_report()
        return output

    def _write_stability_report(self) -> None:
        if self.stability_output is None:
            return
        payload = {
            "nonfinite_loss_steps": self.nonfinite_loss_steps,
            "nonfinite_grad_steps": self.nonfinite_grad_steps,
            "skipped_nonfinite_steps": self.nonfinite_loss_steps + self.nonfinite_grad_steps,
            "global_steps_completed": self.state.global_step,
        }
        write_manifest(self.stability_output, payload)


def make_training_arguments(
    output_dir: Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    bf16: bool,
    fp16: bool,
) -> TrainingArguments:
    kwargs = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="auprc",
        greater_is_better=True,
        report_to=["wandb"],
        logging_steps=10,
        warmup_ratio=0.1,
        seed=seed,
        bf16=bf16,
        fp16=fp16 and not bf16,
        # Caduceus forward only accepts input_ids/labels (no attention_mask).
        remove_unused_columns=True,
        max_grad_norm=0.5,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
        kwargs["save_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
        kwargs["save_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def find_cscore_csvs(dataset_dir: Path) -> Dict[str, Path]:
    found: Dict[str, List[Path]] = {"c1": [], "c2c3": [], "c4": []}
    for csv_path in dataset_dir.rglob("*.csv"):
        stem = csv_path.stem
        for bin_name in found:
            if stem.endswith("_" + bin_name) or csv_path.parent.name == bin_name:
                found[bin_name].append(csv_path)
                break

    resolved: Dict[str, Path] = {}
    for bin_name, paths in found.items():
        if not paths:
            raise FileNotFoundError(f"Could not find {bin_name} CSV under {dataset_dir}")
        unique_paths = sorted(set(paths))
        if len(unique_paths) > 1:
            path_list = "\n".join(str(path) for path in unique_paths)
            raise ValueError(f"Found multiple {bin_name} CSVs under {dataset_dir}:\n{path_list}")
        resolved[bin_name] = unique_paths[0]
    return resolved


def split_cscore_bin(csv_path: Path, seed: int) -> Tuple[Dataset, Dataset, Dataset]:
    sequences, labels = load_sequences(csv_path)
    return build_datasets(sequences, labels, val_size=0.1, test_size=0.2, seed=seed)


def write_manifest(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def train_on_prebuilt_datasets(
    train_ds: Dataset,
    val_ds: Dataset,
    eval_datasets: Dict[str, Dataset],
    output_dir: Path,
    model_name: str,
    model_label: str,
    project: str,
    run_name: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    max_length: int,
    precision: str,
    extra_config: Dict[str, str],
    repo_root: Path,
    run_config: Dict,
    provenance: Dict[str, str],
) -> List[Dict[str, float | str]]:
    run_start_time = datetime.now(timezone.utc).isoformat()
    run_provenance = dict(provenance)
    run_provenance["start_time"] = run_start_time
    bf16, fp16 = precision_to_flags(precision)
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        trust_remote_code=True,
        problem_type="single_label_classification",
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )

    tokenized_train = tokenize_dataset(train_ds, tokenizer, max_length)
    tokenized_val = tokenize_dataset(val_ds, tokenizer, max_length)
    tokenized_eval = {
        name: tokenize_dataset(dataset, tokenizer, max_length)
        for name, dataset in eval_datasets.items()
    }
    data_collator = make_data_collator(tokenizer)

    run_output_dir = output_dir / run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # W&B is training-dynamics only; §6.2 summary CSV is the primary results artifact.
    run = wandb.init(
        project=project,
        name=run_name,
        settings=wandb.Settings(mode=os.environ.get("WANDB_MODE", "offline")),
        config={
            "mode": "cscore_eval",
            "model_name": model_name,
            "model_label": model_label,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "max_length": max_length,
            "precision": precision,
            "bf16": bf16,
            "fp16": fp16,
            **extra_config,
        },
    )

    args = make_training_arguments(
        output_dir=run_output_dir,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
        bf16=bf16,
        fp16=fp16,
    )

    trainer = StableTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        stability_output=run_output_dir / "run_stability.json",
    )
    trainer.add_callback(WandbDynamicsCallback(trainer))

    trainer.train()
    rows: List[Dict[str, float | str]] = []
    for eval_bin, dataset in tokenized_eval.items():
        pred_output = trainer.predict(test_dataset=dataset)
        metrics = binary_metrics_from_logits(pred_output.predictions, pred_output.label_ids)
        wandb.log({f"{eval_bin}/{key}": value for key, value in metrics.items()})
        row: Dict[str, float | str] = {
            "model_name": model_name,
            "model_label": model_label,
            "run_name": run_name,
            "eval_bin": eval_bin,
            **extra_config,
        }
        row.update({col: provenance[col] for col in PROVENANCE_COLS})
        row.update(metrics)
        rows.append(row)

    run_end_time = datetime.now(timezone.utc).isoformat()
    run_provenance["end_time"] = run_end_time
    best_dir = run_output_dir / "best_model"
    trainer.save_model(str(best_dir))
    manifest_payload = {
        "created_at_utc": run_end_time,
        "start_time": run_start_time,
        "end_time": run_end_time,
        "model_name": model_name,
        "model_label": model_label,
        "run_name": run_name,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "seed": seed,
        "max_length": max_length,
        "precision": precision,
        "bf16": bf16,
        "fp16": fp16,
        "wandb_run_id": getattr(run, "id", None),
        **{col: provenance[col] for col in PROVENANCE_COLS},
        **extra_config,
    }
    write_manifest(run_output_dir / "run_manifest.json", manifest_payload)
    write_run_sidecar(
        run_output_dir / "run_sidecar.json",
        config={**run_config, **extra_config, "run_name": run_name},
        provenance=run_provenance,
        extra={
            "wandb_run_id": getattr(run, "id", None),
            "best_model_dir": str(best_dir),
        },
        end_time=run_end_time,
    )
    wandb.finish()
    return rows


def summary_to_viz(summary: pd.DataFrame, model_label: str) -> pd.DataFrame:
    """Long-form CSV for scripts/03_visualize_results.py."""
    rows: List[Dict[str, float | str]] = []
    for _, row in summary.iterrows():
        species = str(row.get("species", "NA"))
        tf = str(row.get("tf", "NA"))
        experiment = str(row.get("experiment", "NA"))
        eval_bin = str(row.get("eval_bin", "NA"))
        task = f"{species}_{tf}_{eval_bin}_{experiment}"
        for metric in ("auprc", "f1"):
            if metric not in row or pd.isna(row[metric]):
                continue
            rows.append(
                {
                    "Model": model_label,
                    "Task": task,
                    "Metric": metric,
                    "Score": float(row[metric]),
                    "species": species,
                    "tf": tf,
                    "eval_bin": eval_bin,
                    "experiment": experiment,
                }
            )
    return pd.DataFrame(rows)


def run_cscore_eval(
    dataset_dir: Path,
    output_dir: Path,
    summary_output: Path,
    viz_output: Path | None,
    model_name: str,
    model_label: str,
    project: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    max_length: int,
    precision: str,
    experiments: List[str],
    combo_name: str | None,
    repo_root: Path,
) -> pd.DataFrame:
    combo_start_time = datetime.now(timezone.utc).isoformat()
    csvs = find_cscore_csvs(dataset_dir)
    run_config = {
        "learning_rate": learning_rate,
        "warmup": 0.1,
        "seed": seed,
        "max_length": max_length,
        "window": max_length,
        "batch_size": batch_size,
        "precision": precision,
        "epochs": epochs,
        "weight_decay": weight_decay,
        "max_grad_norm": 0.5,
        "experiments": experiments,
        "combo_name": combo_name or "NA",
        "model_name": model_name,
        "model_label": model_label,
        "dataset_dir": str(dataset_dir),
        "source_csvs": {k: str(v) for k, v in csvs.items()},
    }
    provenance = collect_provenance(
        repo=repo_root,
        config=run_config,
    )
    provenance["start_time"] = combo_start_time
    splits = {bin_name: split_cscore_bin(path, seed=seed) for bin_name, path in csvs.items()}
    train_splits = {bin_name: split[0] for bin_name, split in splits.items()}
    val_splits = {bin_name: split[1] for bin_name, split in splits.items()}
    test_splits = {bin_name: split[2] for bin_name, split in splits.items()}

    if combo_name:
        species, tf = combo_name.split("_", 1)
    else:
        species, tf = "NA", "NA"

    rows: List[Dict[str, float | str]] = []
    if "A" in experiments:
        rows.extend(
            train_on_prebuilt_datasets(
                train_ds=train_splits["c4"],
                val_ds=val_splits["c4"],
                eval_datasets=test_splits,
                output_dir=output_dir,
                model_name=model_name,
                model_label=model_label,
                project=project,
                run_name="cscore_eval_A_train_c4",
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                seed=seed,
                max_length=max_length,
                precision=precision,
                extra_config={
                    "experiment": "A_train_c4",
                    "train_bins": "c4",
                    "species": species,
                    "tf": tf,
                    "combo_name": combo_name or "NA",
                },
                repo_root=repo_root,
                run_config=run_config,
                provenance=provenance,
            )
        )

    if "B" in experiments:
        combined_train = concatenate_datasets(
            [train_splits["c1"], train_splits["c2c3"], train_splits["c4"]]
        )
        combined_val = concatenate_datasets(
            [val_splits["c1"], val_splits["c2c3"], val_splits["c4"]]
        )
        rows.extend(
            train_on_prebuilt_datasets(
                train_ds=combined_train,
                val_ds=combined_val,
                eval_datasets=test_splits,
                output_dir=output_dir,
                model_name=model_name,
                model_label=model_label,
                project=project,
                run_name="cscore_eval_B_train_combined",
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                seed=seed,
                max_length=max_length,
                precision=precision,
                extra_config={
                    "experiment": "B_train_combined",
                    "train_bins": "c1+c2c3+c4",
                    "species": species,
                    "tf": tf,
                    "combo_name": combo_name or "NA",
                },
                repo_root=repo_root,
                run_config=run_config,
                provenance=provenance,
            )
        )

    combo_end_time = datetime.now(timezone.utc).isoformat()
    provenance["end_time"] = combo_end_time
    summary = pd.DataFrame(rows)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_output, index=False)

    write_run_sidecar(
        summary_output.with_name(f"{summary_output.stem}.run.json"),
        config=run_config,
        provenance=provenance,
        extra={"summary_output": str(summary_output)},
        end_time=combo_end_time,
    )

    if viz_output is not None:
        viz = summary_to_viz(summary, model_label=model_label)
        viz_output.parent.mkdir(parents=True, exist_ok=True)
        viz.to_csv(viz_output, index=False)

    write_manifest(
        output_dir / "combo_manifest.json",
        {
            "created_at_utc": combo_end_time,
            "start_time": combo_start_time,
            "end_time": combo_end_time,
            "combo_name": combo_name,
            "dataset_dir": str(dataset_dir),
            "model_name": model_name,
            "model_label": model_label,
            "experiments": experiments,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "max_length": max_length,
            "precision": precision,
            "summary_output": str(summary_output),
            "viz_output": str(viz_output) if viz_output else None,
            "source_csvs": {k: str(v) for k, v in csvs.items()},
            **{col: provenance[col] for col in PROVENANCE_COLS},
        },
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune PlantCAD2 for PETAL c-score TF-binding benchmarks."
    )
    parser.add_argument(
        "--mode",
        choices=["cscore_eval"],
        default="cscore_eval",
        help="Only cscore_eval is supported in 02b (match Phase-2 BPE protocol).",
    )
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--summary_output",
        type=Path,
        default=Path("results/plantcad2/cscore_summary.csv"),
    )
    parser.add_argument(
        "--viz_output",
        type=Path,
        default=Path("results/plantcad2/viz_plantcad2.csv"),
        help="Long-form Model/Task/Metric/Score CSV for 03_visualize_results.py",
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--model_label", type=str, default=DEFAULT_MODEL_LABEL)
    parser.add_argument("--project", type=str, default="PETAL-benchmark-plantcad2")
    parser.add_argument("--combo_name", type=str, default=None, help="e.g. Ath_AT1G18330")
    parser.add_argument(
        "--experiments",
        type=str,
        default="A,B",
        help="Comma-separated: A, B, or A,B",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Keep 512 to match BPE / baumgart 512bp windows (PlantCAD2 max is 8192).",
    )
    parser.add_argument(
        "--precision",
        choices=["bf16", "fp16", "fp32"],
        default="fp32",
        help="AMP mode (default fp32 for small-data stability; bf16/fp16 optional).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    experiments = [e.strip().upper() for e in args.experiments.split(",") if e.strip()]
    if not experiments or any(e not in {"A", "B"} for e in experiments):
        raise ValueError("--experiments must be a subset of A,B")

    if args.max_length != 512:
        print(
            f"WARNING: max_length={args.max_length}. Baumgart datasets are 512 bp; "
            "non-512 values break strict BPE parity."
        )

    summary = run_cscore_eval(
        dataset_dir=expand_path(args.dataset_dir),
        output_dir=expand_path(args.output_dir),
        summary_output=expand_path(args.summary_output),
        viz_output=expand_path(args.viz_output) if args.viz_output else None,
        model_name=args.model_name,
        model_label=args.model_label,
        project=args.project,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        max_length=args.max_length,
        precision=args.precision,
        experiments=experiments,
        combo_name=args.combo_name,
        repo_root=repo_root,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
