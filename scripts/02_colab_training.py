#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
from datasets import Dataset


def numpy_softmax(logits: np.ndarray) -> np.ndarray:
    """Stable softmax."""
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)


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


def compute_metrics_fn(eval_pred) -> Dict[str, float]:
    """Compute Accuracy, F1, and AUPRC (threshold=0.5 for F1/Accuracy)."""
    logits, labels = eval_pred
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Plant-DNABERT-BPE for TF binding tasks.")
    parser.add_argument("--data", type=Path, required=True, help="Path to input CSV with columns: sequence,label")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to store model checkpoints and logs")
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
    train_and_evaluate(
        data_csv=args.data,
        output_dir=args.output_dir,
        model_name=args.model_name,
        project=args.project,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()


