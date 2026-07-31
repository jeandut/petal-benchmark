#!/bin/bash
#SBATCH --job-name=petal_build
#SBATCH --account=co_moilab
#SBATCH --partition=savio2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --time=12:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_build_%j.log

module load python/3.11.6-gcc-11.4.0
source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"
cd "${REPO_ROOT}"
bash scripts/run_all_tfs.sh
