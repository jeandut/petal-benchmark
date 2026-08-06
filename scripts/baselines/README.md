# Ath baseline ladder

Classical baselines and **modality-specific supervised comparators** for TF binding / ATAC / methyl smoke combos on Ath (breadth species idle).

## Supervised modality-specific rungs (required)

Published tools per modality:

| Modality | Tool | Wrapper | Status (2026-08-05) |
|----------|------|---------|---------------------|
| TF binding | [deepTFBS](https://github.com/cma2015/deepTFBS) | `deeptfbs_run.py` | PARTIAL — install + encode OK; predict needs `malab/deeptfbs` weights |
| Accessibility | [ChromBPNet](https://github.com/kundajelab/chrombpnet) | `chrombpnet_run.py` | PARTIAL — install OK; blocked without Ath ATAC BAM + bias model |
| Methylation | [DeepSignal-Plant](https://github.com/PengNi/deepsignal-plant) | `deepsignal_plant_run.py` | BLOCKED — requires Nanopore FAST5/POD5 (not in repo) |

Details: `data/logs/supervised_comparators_ath.md`.

### Venvs

| Tool | Venv | Install |
|------|------|---------|
| deepTFBS | `.venvs/deeptfbs` | `pip install tensorflow==2.8.0 numpy==1.23.4 protobuf==3.20.3 biopython h5py` |
| ChromBPNet | `.venvs/chrombpnet` | `pip install chrombpnet` (Python 3.10) |
| DeepSignal-Plant | `.venvs/deepsignal_plant` | `pip install deepsignal-plant` |

Clone deepTFBS to `tools/deepTFBS` if missing. Ath published split: `tools/deepTFBS/data_split/` (chr4 test holdout).

## I/O contract

**Input** (all five classical baselines):

- BED/TSV: `chrom,start,end,label` (+ optional `window_id`, `sequence`)
- Sequence CSV: `sequence,label` (baumgart combo bins)

**Output** scores TSV:

`window_id,chrom,start,end,label,score,model`

## Rung → evaluation setting

| Baseline | Script | Setting | Rationale |
|----------|--------|---------|-----------|
| GC + logit | `gc_logit.py` | **probed** | Logistic regression fit on train split |
| 6-mer linear | `kmer6_linear.py` | **probed** | k-mer counts + linear classifier on train |
| gkmSVM | `gkmsvm_run.py` | **probed** | gkmSVM trained on train FASTA |
| phyloP | `phylop_score.py` | **zero-shot** | Raw conservation score (mean/max from `Ath.bw`) |
| PWM/FIMO | `pwm_fimo.py` | **zero-shot** | Max motif log-odds (FIMO if on PATH, else PWM fallback) |

## Splits

Seed `42`, stratified **70/15/15** train/val/test via `scripts/baselines/io.py`. Fit only on **train**.

## Smoke run

```bash
# from repo root; use petal_train venv for torch/sklearn
.venvs/petal_train/bin/python scripts/baselines/run_ladder_ath_smoke.py --combo Ath_AT1G19210
```

Writes per-baseline scores under `model_outputs/baselines/ath_smoke/` and `data/logs/ath_ladder_smoke.md`.

Builds eval manifest: `data/processed/eval/Ath_TF_AT1G19210_manifest.tsv.gz` (§6.2 schema + Ath TE covariates when coords available).

### §6.2 provenance columns

Every eval manifest row and downstream results table should carry:

`git_sha`, `data_version`, `config_hash`, `run_id`

Helpers live in `scripts/provenance.py`; eval manifests also write `{stem}.run.json` sidecars via `scripts/eval_harness/schema_writer.py`.

## gkmSVM install

If `gkmSVM` is not on PATH:

```bash
bash scripts/baselines/install_gkmsvm.sh
export PATH=$PWD/tools/ls-gkm/bin:$PATH
```

Smoke marks gkmSVM **BLOCKED** when the binary is missing.

## phyloP notes

- Track: `data/ref/phylop/Ath_Cru/phyloP_Ath/Ath.bw`
- Requires `pyBigWig` and genomic coordinates
- Sequence-only CSV combos → **SKIP** with note (no chrom/start/end)

## Supervised comparator smoke

```bash
.venvs/deeptfbs/bin/python scripts/baselines/deeptfbs_run.py \
  --out model_outputs/baselines/ath_smoke/Ath_AT1G19210_deeptfbs.tsv
.venvs/chrombpnet/bin/python scripts/baselines/chrombpnet_run.py \
  --out model_outputs/baselines/ath_smoke/Ath_chrombpnet.tsv
.venvs/deepsignal_plant/bin/python scripts/baselines/deepsignal_plant_run.py \
  --out model_outputs/baselines/ath_smoke/Ath_deepsignal_plant.tsv
```

- Motifs: `data/raw/motifs/JASPAR2024_CORE_plants/`
- Prefers `fimo` on PATH; otherwise reuses PWM log-odds scanner (see `track_b_negatives.py`)
