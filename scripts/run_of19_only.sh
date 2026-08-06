#!/bin/bash
#SBATCH --job-name=of_u19
#SBATCH --account=fc_moilab
#SBATCH --partition=savio2
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/data/logs/of_u19_%j.out
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/data/logs/of_u19_%j.err
set -euo pipefail
REPO=/global/scratch/users/krishijaladi/petal-benchmark
cd "$REPO"
NPROC=${SLURM_CPUS_PER_TASK:-24}
TOOLS=$REPO/tools
VENV=$TOOLS/orthofinder_venv
export PATH="$TOOLS:$TOOLS/OrthoFinder_source/scripts_of/bin:$VENV/bin:$PATH"
OFIN=$REPO/data/ref/orthofinder_inputs_U19
OUT=$REPO/data/ref/orthofinder/U19
LOG=$REPO/data/logs/of_u19_gate.md
rm -rf "$OUT"
# OrthoFinder creates OUT itself; pre-creating it triggers "already exists" error
echo "# OF U19" > "$LOG"
echo "start $(date -Is) nproc=$NPROC nfa=$(ls "$OFIN"/*.fa | wc -l)" >> "$LOG"
START=$(date +%s)
python "$TOOLS/OrthoFinder_source/orthofinder.py" -f "$OFIN" -o "$OUT" -t "$NPROC" -a "$NPROC" -S diamond
END=$(date +%s)
echo "wall_sec=$((END-START)) wall_min=$(( (END-START)/60 ))" >> "$LOG"
RES=$(find "$OUT" -maxdepth 2 -type d -name Orthogroups | head -1)
OGDIR=$(dirname "$RES")
NOG=$(wc -l < "$RES/Orthogroups.tsv")
NSCO=$(wc -l < "$RES/Orthogroups_SingleCopyOrthologues.txt")
BASE=7442
python3 - <<PY
sco=$NSCO; base=$BASE
pct=100.0*sco/base
ok = sco >= 2000 and sco >= 0.25*base
open("$LOG","a").write(f"OGs={$NOG} SCO={sco} baseline={base} pct={pct:.1f}% GATE={'PASS' if ok else 'FAIL'}\\n")
print('GATE', 'PASS' if ok else 'FAIL', 'SCO', sco)
raise SystemExit(0 if ok else 4)
PY
GATE=$?
ln -sfn "$OGDIR" "$OUT/Results_U19"
if [[ $GATE -eq 0 ]]; then
  bash "$REPO/scripts/overnight_post_of.sh" "$OGDIR"
else
  echo "SCO GATE FAIL — stop; fallback clade-split+RBH" >> "$LOG"
  exit 4
fi
