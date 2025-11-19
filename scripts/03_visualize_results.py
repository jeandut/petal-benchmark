#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def configure_style() -> None:
    sns.set_theme(context="paper", style="whitegrid", font_scale=1.2)


def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"Model", "Task", "Metric", "Score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df = df.dropna(subset=["Score"])
    return df


def plot_bar(df: pd.DataFrame, out_path: Path) -> None:
    g = sns.catplot(
        data=df,
        x="Task",
        y="Score",
        hue="Metric",
        col="Model",
        kind="bar",
        height=4,
        aspect=1.1,
        sharey=False,
    )
    g.set_titles("{col_name}")
    g.set_axis_labels("Task", "Score")
    for ax in g.axes.flatten():
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=45)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(g.fig)


def plot_heatmaps(df: pd.DataFrame, out_dir: Path) -> None:
    tasks = df["Task"].unique()
    models = df["Model"].unique()
    metrics = sorted(df["Metric"].unique())
    if len(tasks) <= 1 or len(models) <= 1:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in metrics:
        sub = df[df["Metric"] == metric].copy()
        pivot = sub.pivot_table(index="Task", columns="Model", values="Score", aggfunc="mean")
        plt.figure(figsize=(1.2 * max(3, len(models)), 1.0 * max(3, len(tasks))))
        ax = sns.heatmap(pivot, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", cbar_kws={"label": metric})
        ax.set_xlabel("Model")
        ax.set_ylabel("Task")
        out_file = out_dir / f"heatmap_{metric}.png"
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize benchmarking results.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with columns: Model,Task,Metric,Score")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to write figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()
    df = load_results(args.input)
    bar_path = args.output_dir / "barplot.png"
    plot_bar(df, bar_path)
    plot_heatmaps(df, args.output_dir)


if __name__ == "__main__":
    main()


