#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import wandb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from datasets import Dataset, concatenate_datasets


def numpy_softmax(logits: np.ndarray) -> np.ndarray:
    """Stable softmax."""
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)


def expand_path(path: Path) -> Path:
    return Path(os.path.expanduser(str(path))).resolve()


def load_sequences(csv_path: Path) -> Tuple[List[str], List[int]]:
    """Load sequences and labels from CSV."""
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
    """Create HF Datasets for deterministic train/val/test splits."""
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
    """Tokenize a dataset with the provided tokenizer."""
    def _tok(batch: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    return dataset.map(_tok, batched=True, remove_columns=["text"])


def binary_metrics_from_logits(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    if logits.ndim == 1 or logits.shape[1] == 1:
        # Single-logit case (rare for 2-class), convert via sigmoid
        probs_pos = 1.0 / (1.0 + np.exp(-logits.squeeze()))
    else:
        probs = numpy_softmax(logits)
        probs_pos = probs[:, 1]
    preds = (probs_pos >= 0.5).astype(int)
    acc = float(accuracy_score(labels, preds))
    auprc = float(average_precision_score(labels, probs_pos))
    f1 = float(f1_score(labels, preds))
    return {"accuracy": acc, "auprc": auprc, "f1": f1}


def compute_metrics_fn(eval_pred) -> Dict[str, float]:
    """Compute Accuracy, F1, and AUPRC (threshold=0.5 for F1/Accuracy)."""
    logits, labels = eval_pred
    return binary_metrics_from_logits(logits, labels)


def train_and_evaluate(
    data_csv: Path,
    output_dir: Path,
    model_name: str,
    project: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    max_length: int,
) -> Dict[str, float]:
    """Fine-tune a Genomic Foundation Model for binary classification with priority on AUPRC."""
    set_seed(seed)
    sequences, labels = load_sequences(data_csv)
    train_ds, val_ds, test_ds = build_datasets(sequences, labels, val_size=0.1, test_size=0.2, seed=seed)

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
    tokenized_test = tokenize_dataset(test_ds, tokenizer, max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    output_dir.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=project,
        config={
            "model_name": model_name,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "max_length": max_length,
        },
    )
    wandb.watch(model, log="all", log_freq=50)
    # Model topology snapshot
    try:
        num_params = sum(p.numel() for p in model.parameters())
        wandb.log({"model/num_parameters": int(num_params), "model/class_name": model.__class__.__name__})
    except Exception:
        pass

    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="auprc",
        greater_is_better=True,
        report_to=["wandb"],
        logging_steps=50,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )

    trainer.train()
    metrics = trainer.evaluate(eval_dataset=tokenized_test)
    # Predictions for confusion matrix and per-class metrics
    pred_output = trainer.predict(test_dataset=tokenized_test)
    logits = pred_output.predictions
    labels_np = pred_output.label_ids
    if logits.ndim == 1 or logits.shape[1] == 1:
        probs_pos = 1.0 / (1.0 + np.exp(-logits.squeeze()))
    else:
        probs = numpy_softmax(logits)
        probs_pos = probs[:, 1]
    preds_np = (probs_pos >= 0.5).astype(int)
    precision, recall, fscore, support = precision_recall_fscore_support(
        labels_np, preds_np, labels=[0, 1], average=None, zero_division=0
    )
    cm_plot = wandb.plot.confusion_matrix(
        y_true=labels_np.tolist(),
        preds=preds_np.tolist(),
        class_names=["NEGATIVE", "POSITIVE"],
    )
    wandb.log(
        {
            "test/accuracy": float(accuracy_score(labels_np, preds_np)),
            "test/auprc": float(average_precision_score(labels_np, probs_pos)),
            "test/f1": float(f1_score(labels_np, preds_np)),
            "test/precision_class_0": float(precision[0]),
            "test/recall_class_0": float(recall[0]),
            "test/precision_class_1": float(precision[1]),
            "test/recall_class_1": float(recall[1]),
            "confusion_matrix": cm_plot,
        }
    )
    trainer.save_model(str(output_dir / "best_model"))
    wandb.log(metrics)
    wandb.finish()
    return {k: float(v) for k, v in metrics.items()}


def find_cscore_csvs(dataset_dir: Path) -> Dict[str, Path]:
    """Find exactly one c1, c2c3, and c4 CSV under a dataset directory."""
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


def train_on_prebuilt_datasets(
    train_ds: Dataset,
    val_ds: Dataset,
    eval_datasets: Dict[str, Dataset],
    output_dir: Path,
    model_name: str,
    project: str,
    run_name: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    max_length: int,
    extra_config: Dict[str, str],
) -> List[Dict[str, float | str]]:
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
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    run_output_dir = output_dir / run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=project,
        name=run_name,
        config={
            "mode": "cscore_eval",
            "model_name": model_name,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "max_length": max_length,
            **extra_config,
        },
    )
    wandb.watch(model, log="all", log_freq=50)

    args = TrainingArguments(
        output_dir=str(run_output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="auprc",
        greater_is_better=True,
        report_to=["wandb"],
        logging_steps=50,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )

    trainer.train()
    rows: List[Dict[str, float | str]] = []
    for eval_bin, dataset in tokenized_eval.items():
        pred_output = trainer.predict(test_dataset=dataset)
        metrics = binary_metrics_from_logits(pred_output.predictions, pred_output.label_ids)
        wandb.log({f"{eval_bin}/{key}": value for key, value in metrics.items()})
        row: Dict[str, float | str] = {
            "run_name": run_name,
            "eval_bin": eval_bin,
            **extra_config,
        }
        row.update(metrics)
        rows.append(row)

    trainer.save_model(str(run_output_dir / "best_model"))
    wandb.finish()
    return rows


def run_cscore_eval(
    dataset_dir: Path,
    output_dir: Path,
    summary_output: Path,
    model_name: str,
    project: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    max_length: int,
) -> pd.DataFrame:
    csvs = find_cscore_csvs(dataset_dir)
    splits = {bin_name: split_cscore_bin(path, seed=seed) for bin_name, path in csvs.items()}
    train_splits = {bin_name: split[0] for bin_name, split in splits.items()}
    val_splits = {bin_name: split[1] for bin_name, split in splits.items()}
    test_splits = {bin_name: split[2] for bin_name, split in splits.items()}

    rows: List[Dict[str, float | str]] = []
    rows.extend(
        train_on_prebuilt_datasets(
            train_ds=train_splits["c4"],
            val_ds=val_splits["c4"],
            eval_datasets=test_splits,
            output_dir=output_dir,
            model_name=model_name,
            project=project,
            run_name="cscore_eval_A_train_c4",
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
            max_length=max_length,
            extra_config={"experiment": "A_train_c4", "train_bins": "c4"},
        )
    )

    combined_train = concatenate_datasets([train_splits["c1"], train_splits["c2c3"], train_splits["c4"]])
    combined_val = concatenate_datasets([val_splits["c1"], val_splits["c2c3"], val_splits["c4"]])
    rows.extend(
        train_on_prebuilt_datasets(
            train_ds=combined_train,
            val_ds=combined_val,
            eval_datasets=test_splits,
            output_dir=output_dir,
            model_name=model_name,
            project=project,
            run_name="cscore_eval_B_train_combined",
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
            max_length=max_length,
            extra_config={"experiment": "B_train_combined", "train_bins": "c1+c2c3+c4"},
        )
    )

    summary = pd.DataFrame(rows)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_output, index=False)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Plant-DNABERT-BPE for TF binding tasks.")
    parser.add_argument("--mode", choices=["standard", "cscore_eval"], default="standard", help="Training/evaluation mode")
    parser.add_argument("--data", type=Path, help="Path to input CSV with columns: sequence,label")
    parser.add_argument("--dataset_dir", type=Path, help="Directory containing c1, c2c3, and c4 CSVs")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to store model checkpoints and logs")
    parser.add_argument(
        "--summary_output",
        type=Path,
        default=Path("results/cscore_summary.csv"),
        help="CSV summary path for --mode cscore_eval",
    )
    parser.add_argument("--model_name", type=str, default="zhangtaolab/plant-dnabert-BPE", help="HF model ID or path")
    parser.add_argument("--project", type=str, default="PETAL-benchmark", help="Weights & Biases project name")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=512, help="Max sequence length for tokenizer")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = expand_path(args.output_dir)
    if args.mode == "standard":
        if args.data is None:
            raise ValueError("--data is required when --mode standard")
        train_and_evaluate(
            data_csv=expand_path(args.data),
            output_dir=output_dir,
            model_name=args.model_name,
            project=args.project,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            seed=args.seed,
            max_length=args.max_length,
        )
        return

    if args.dataset_dir is None:
        raise ValueError("--dataset_dir is required when --mode cscore_eval")
    summary = run_cscore_eval(
        dataset_dir=expand_path(args.dataset_dir),
        output_dir=output_dir,
        summary_output=expand_path(args.summary_output),
        model_name=args.model_name,
        project=args.project,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        max_length=args.max_length,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()


