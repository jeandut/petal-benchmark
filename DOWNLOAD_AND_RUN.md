# PETAL Colab Runbook

## Step 1: Package the complete datasets on Savio

From a Savio login shell:

```bash
cd ~/petal-benchmark
bash scripts/package_colab_inputs.sh
```

This creates:

```text
~/petal-benchmark/colab_upload/petal_colab_inputs.tar.gz
```

The archive contains only complete `c1`, `c2c3`, and `c4` dataset CSVs, plus the Colab notebook.

## Step 2: Copy the archive to your laptop terminal

From your laptop terminal:

```bash
scp krishijaladi@hpc.brc.berkeley.edu:~/petal-benchmark/colab_upload/petal_colab_inputs.tar.gz .
mkdir petal_colab_inputs
tar -xzf petal_colab_inputs.tar.gz -C petal_colab_inputs
```

## Step 3: Upload to Google Drive

In Google Drive, create this folder:

```text
MyDrive/petal-benchmark/
```

Upload these from your extracted archive:

```text
petal-benchmark/baumgart_datasets/
petal-benchmark/scripts/petal_colab_training.ipynb
```

After upload, Drive should contain:

```text
MyDrive/petal-benchmark/baumgart_datasets/*.csv
MyDrive/petal-benchmark/scripts/petal_colab_training.ipynb
```

## Step 4: Run the Colab notebook

Open Google Colab.

Upload/open:

```text
petal_colab_training.ipynb
```

Then:

1. `Runtime > Change runtime type`
2. Pick a GPU runtime, ideally A100 or L4.
3. Click `Runtime > Run all`.
4. Approve Google Drive mounting when prompted.
5. Log in to W&B when prompted, or skip W&B by editing the notebook to disable it.

The notebook automatically discovers complete TF/species combinations under:

```text
/content/drive/MyDrive/petal-benchmark/baumgart_datasets/
```

It runs both PETAL experiments:

```text
Experiment A: train c4, evaluate c1/c2c3/c4
Experiment B: train combined c1+c2c3+c4, evaluate c1/c2c3/c4
```

## Step 5: Get results

Results saved to:

```text
MyDrive/petal-benchmark/results/cscore_summary.csv
```

Figures are saved to:

```text
MyDrive/petal-benchmark/results/
```

You can inspect partial results while the notebook runs by opening the notebook outputs or checking the Drive `results/` folder.

## Expected runtime

The current complete dataset set is 12 TF/species combinations.

That means:

```text
12 combinations x 2 experiments = 24 training runs
```

Expected wall time:

```text
A100: ~4-6 hours
L4: ~6-10 hours
T4: ~8-14 hours
```