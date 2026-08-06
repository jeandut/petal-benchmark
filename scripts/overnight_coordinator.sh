#!/bin/bash
# Coordinator: wait for fetches → build proteomes → sbatch OF if not already on compute node
set -euo pipefail
REPO=/global/scratch/users/krishijaladi/petal-benchmark
cd "$REPO"
LOG=$REPO/data/logs/overnight_coordinator.log
exec > >(tee -a "$LOG") 2>&1
echo "COORD START $(date -Is)"

# Wait up to 3h for key downloads
for i in $(seq 1 90); do
  n_ann=$(find data/ref/annotations -name '*.gz' -size +1k 2>/dev/null | wc -l)
  sbi_pep=$([[ -s data/ref/assemblies/Sbi/raw/Sbi_NCBIv3.protein.faa.gz ]] && echo 1 || echo 0)
  spo=$([[ -s data/ref/annotations/Spo/Spo.protein_primary.fa.gz ]] && echo 1 || echo 0)
  echo "t=${i}0s ann_gz=$n_ann sbi_pep=$sbi_pep spo=$spo"
  # Expect ~16 annot files (8 spp * gff+pep) + spo 2 + sbi 3
  if [[ "$n_ann" -ge 14 && "$sbi_pep" -eq 1 ]]; then
    echo "FETCH THRESHOLD MET"
    break
  fi
  sleep 120
done

# Stage Sbi if fa present
if [[ -s data/ref/assemblies/Sbi/raw/Sbi_NCBIv3.fa.gz ]]; then
  python3 - <<'PY'
import gzip
from pathlib import Path
src=Path('data/ref/assemblies/Sbi/raw/Sbi_NCBIv3.fa.gz')
out=Path('data/ref/assemblies/Sbi/Sbi.fa')
with gzip.open(src,'rt') as fin, out.open('w') as fout:
    for line in fin:
        if line.startswith('>'):
            fout.write('>'+line[1:].split()[0]+'\n')
        else:
            fout.write(line)
sizes=[]; name=None; n=0
with out.open() as fh:
    for line in fh:
        if line.startswith('>'):
            if name is not None: sizes.append(f'{name}\t{n}')
            name=line[1:].strip(); n=0
        else: n+=len(line.strip())
    if name is not None: sizes.append(f'{name}\t{n}')
Path('data/ref/assemblies/Sbi/Sbi.chrom.sizes').write_text('\n'.join(sizes)+'\n')
print('staged Sbi.fa', out.stat().st_size)
PY
  gunzip -c data/ref/assemblies/Sbi/raw/Sbi_NCBIv3.gff.gz > data/ref/assemblies/Sbi/Sbi.gff3 || true
fi

# Ensure Fve/Stu pep
[[ -s data/ref/assemblies/Fve/Fve.protein_primary.fa ]] || echo "WARN Fve pep missing"
[[ -s data/ref/assemblies/Stu/Stu.protein_primary.fa ]] || echo "WARN Stu pep missing"

python3 scripts/build_of19_proteomes.py | tee data/logs/build_of19_proteomes.log
N=$(ls data/ref/orthofinder_inputs_U19/*.fa 2>/dev/null | wc -l)
echo "Proteomes: $N"
cat data/ref/orthofinder_inputs_U19/STATUS.tsv || true

if [[ "$N" -lt 15 ]]; then
  echo "STOP: only $N proteomes — not launching OF"
  exit 2
fi

# Prefer sbatch for OF long run
chmod +x scripts/overnight_fetch_of19.sh scripts/overnight_post_of.sh scripts/run_of19_only.sh 2>/dev/null || true

# Dedicated OF-only sbatch (fetches already done)
cat > scripts/run_of19_only.sh <<'EOF'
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
mkdir -p "$OUT"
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
EOF
chmod +x scripts/run_of19_only.sh

JOB=$(sbatch scripts/run_of19_only.sh | awk '{print $4}')
echo "Submitted OF job $JOB"
echo "$JOB" > data/logs/of_u19_jobid.txt

# Kick Phase 6 + S4 extract now (don't wait for OF)
python3 scripts/phase6_checkers.py > data/logs/phase6_overnight.out 2>&1 || true
python3 - <<'PY' > data/logs/methyl_s4_x12.out 2>&1
import sys
sys.path.insert(0,'scripts')
from pathlib import Path
from track_5_4_gbm_axis import load_table_s4
gene_classes, counts = load_table_s4()
panel=["Ath","Aly","Bol","Cru","Esa","Osa","Ptr","Sbi","Fve","Sly","Bdi","Gma"]
out=Path('data/processed/methylation/gene_classes'); out.mkdir(parents=True, exist_ok=True)
for sp in panel:
    gc=gene_classes.get(sp) or {}
    buckets={"gbM":[],"teM":[],"UM":[]}
    for gid,cls in gc.items():
        if cls=="CG-gbm": buckets["gbM"].append(gid)
        elif cls in ("CHG-gene","CHH-gene"): buckets["teM"].append(gid)
        elif cls=="UM": buckets["UM"].append(gid)
    for b,ids in buckets.items():
        (out/f"{sp}_{b}.tsv").write_text("gene_id\n"+"\n".join(ids)+("\n" if ids else ""))
    print(f"{sp}: gbM={len(buckets['gbM'])} teM={len(buckets['teM'])} UM={len(buckets['UM'])} total={len(gc)}")
PY

# Update registry Sbi note
python3 - <<'PY'
import csv
from pathlib import Path
p=Path('data/ref/assembly_registry.tsv')
rows=list(csv.DictReader(p.open(), delimiter='\t'))
cols=rows[0].keys() if rows else []
# rewrite
fieldnames=list(csv.DictReader(p.open(), delimiter='\t').fieldnames)
out=[]
for r in csv.DictReader(p.open(), delimiter='\t'):
    if r['species_code']=='Sbi':
        base='/global/scratch/users/krishijaladi/petal-benchmark/data/ref/assemblies/Sbi'
        if Path(f'{base}/Sbi.fa').exists():
            r['fasta_path']=f'{base}/Sbi.fa'
            r['gff3_path']=f'{base}/Sbi.gff3'
            r['chromsizes_path']=f'{base}/Sbi.chrom.sizes'
            r['assembly_version']='NCBIv3 (Lu-compatible interim)'
            r['annotation_version']='NCBIv3 Gnomon'
            r['source']='NCBI'
            r['ncbi_accession']='GCF_000003195.3'
            r['status']='lu_ok_multidap_tape'
            r['notes']='Lu BED matches NCBIv3 Chr01 lengths. multiDAP chromosome_* = Phytozome v2.1 ONLY — still tape 660288. Do not use NCBIv3 for multiDAP TF lift.'
            r['date_frozen']='2026-08-04'
    out.append(r)
with p.open('w', newline='') as fh:
    w=csv.DictWriter(fh, fieldnames=fieldnames, delimiter='\t', lineterminator='\n')
    w.writeheader(); w.writerows(out)
print('registry Sbi updated')
PY

echo "COORD END $(date -Is)"
