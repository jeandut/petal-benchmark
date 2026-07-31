#!/usr/bin/env bash
#SBATCH --job-name=petal_cad2_agg
#SBATCH --account=co_moilab
#SBATCH --partition=savio2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/logs/petal_cad2_agg_%j.log

set -euo pipefail
module load python/3.11.6-gcc-11.4.0 || true
source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"
cd "${REPO_ROOT}"
AGGREGATE_ONLY=1 bash scripts/run_savio_plantcad2.sh
