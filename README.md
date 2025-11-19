## PETAL Benchmark (Plant Evaluation of Transformers and Adapted Language models)

PETAL evaluates whether hierarchical learning helps in plant regulatory genomics. The core hypothesis is the hierarchy hypothesis: learning epigenetic syntax (e.g., DNA methylation patterns) improves downstream regulatory tasks (e.g., transcription factor binding prediction) via transfer learning. This repository provides a clean, minimal, and modular pipeline to benchmark a single foundation model (Plant-DNABERT-BPE) and is designed to easily swap in other architectures (e.g., PlantCaduceus).

### Directory structure
- `scripts/`: entrypoints for data preparation, training, and visualization
- `requirements.txt`: Python dependencies for Colab/local environments
- External data and outputs live outside the repo; pass all paths via CLI flags

### Quickstart

#### 1) HPC data preparation (bedtools workflow)
Balanced positives (peaks) and negatives (shuffled, non-overlapping), filtered to remove ambiguous bases.

```bash
python scripts/01_cluster_data_prep.py \
  --narrowPeak /path/to/peaks.narrowPeak \
  --genome /path/to/genome.fa \
  --output /path/to/dataset.csv \
  --seed 42
```

Notes:
- Requires `bedtools`. If `<genome>.fai` is missing, the script attempts `samtools faidx`. If unavailable, it computes sizes directly from the FASTA stream.
- Output CSV has columns `sequence,label`.

#### 2) Colab training (HuggingFace Trainer + Weights & Biases)
Fine-tune `zhangtaolab/plant-dnabert-BPE` for binary classification. AUPRC is the selection metric; the best model is saved.

```bash
pip install -r requirements.txt

python scripts/02_colab_training.py \
  --data /content/dataset.csv \
  --output_dir /content/outputs \
  --project petal-benchmark \
  --model_name zhangtaolab/plant-dnabert-BPE \
  --batch_size 16 \
  --epochs 3 \
  --learning_rate 2e-5 \
  --weight_decay 0.01 \
  --seed 42 \
  --max_length 512
```

#### 3) Visualization (publication-ready figures)
Given an aggregated CSV of results across models/tasks/metrics, generate bar plots and heatmaps.

```bash
python scripts/03_visualize_results.py \
  --input /path/to/results.csv \
  --output_dir ./figures
```

Expected input schema:
- `Model` (e.g., `Plant-DNABERT-BPE`)
- `Task` (e.g., `TF_BINDING_XYZ`)
- `Metric` (e.g., `auprc`, `f1`)
- `Score` (0–1)

### Design notes
- Modular, strictly-typed Python functions; robust CLI arguments; no hardcoded paths.
- Data prep uses standard bedtools primitives (`getfasta`, `shuffle`).
- Training uses HuggingFace `Trainer` with `trust_remote_code=True` to load genomic models, logging to Weights & Biases.
- Visualization uses seaborn “paper” context for publication-ready figures.


