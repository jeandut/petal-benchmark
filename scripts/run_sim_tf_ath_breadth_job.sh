#!/bin/bash
#SBATCH --job-name=sim_tf_ath_brd
#SBATCH --account=fc_moilab
#SBATCH --partition=savio2
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=04:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/data/logs/sim_tf_ath_breadth_%x_%j.out
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/data/logs/sim_tf_ath_breadth_%x_%j.err

# §2.4 TF modality — Ath↔one breadth species (bidirectional megablast).
# Usage: SPECIES=Aly sbatch scripts/run_sim_tf_ath_breadth_job.sh
#    or: sbatch --export=ALL,SPECIES=Osa scripts/run_sim_tf_ath_breadth_job.sh
set -euo pipefail

SPECIES="${SPECIES:-${1:-}}"
if [[ -z "$SPECIES" ]]; then
  echo "ERROR: set SPECIES env var or pass as first argument" >&2
  exit 1
fi

module load gcc/11.4.0 blast-plus/2.14.1
REPO=/global/scratch/users/krishijaladi/petal-benchmark
OUT=$REPO/data/ref/similarity
TMP=$OUT/tmp_tf_breadth/${SPECIES}
mkdir -p "$OUT" "$TMP"
HALF=256

ATH_PEAKS=$REPO/data/processed/tf_binding/Ath_peaks_normalized.tsv.gz
ATH_CS=$REPO/data/ref/assemblies/Ath/Ath.chrom.sizes
ATH_FA=$REPO/data/ref/assemblies/Ath/Ath.fa.softmasked
[[ -s "$ATH_FA" ]] || ATH_FA=$REPO/data/ref/assemblies/Ath/Ath.fa

extract_fa() {
  local peaks="$1" genome="$2" outfa="$3" chromsizes="$4"
  python3.9 - "$peaks" "$genome" "$outfa" "$chromsizes" "$HALF" <<'PY'
import gzip,sys
peaks,genome,outfa,cs,half = sys.argv[1:6]
half=int(half)
sizes={}
for line in open(cs):
  c,L=line.split()[:2]; sizes[c]=int(L)
seq={}; name=None; buf=[]
with open(genome) as f:
  for line in f:
    if line.startswith('>'):
      if name: seq[name]=''.join(buf)
      name=line[1:].split()[0]; buf=[]
    else: buf.append(line.strip())
if name: seq[name]=''.join(buf)
n=0; skip=0
op=gzip.open if peaks.endswith('.gz') else open
with op(peaks,'rt') as fin, open(outfa,'w') as fout:
  hdr=fin.readline().rstrip().split('\t')
  ix={h:i for i,h in enumerate(hdr)}
  for line in fin:
    p=line.rstrip().split('\t')
    chrom=p[ix['peak_chr']]; start=int(p[ix['peak_start']]); end=int(p[ix['peak_end']])
    summit=int(float(p[ix['abs_peak_summit']]))
    s=max(0, summit-half); e=summit+half
    if chrom not in seq or chrom not in sizes: skip+=1; continue
    e=min(e, sizes[chrom])
    if e-s < 50: skip+=1; continue
    sub=seq[chrom][s:e]
    if 'N' in sub.upper() and sub.upper().count('N')>10: skip+=1; continue
    pid=p[ix.get('peak_name',0)] if 'peak_name' in ix else f"{chrom}:{s}-{e}"
    fout.write(f">{pid}|{chrom}:{s}-{e}\n{sub}\n"); n+=1
print(f"wrote {n} skipped {skip} -> {outfa}", flush=True)
PY
}

echo "HOST=$(hostname) DATE=$(date -Iseconds) SPECIES=$SPECIES"
extract_fa "$ATH_PEAKS" "$ATH_FA" "$TMP/Ath_tf_windows.fa" "$ATH_CS"
makeblastdb -in "$ATH_FA" -dbtype nucl -out "$TMP/Ath_db" -parse_seqids

PEAKS=$REPO/data/processed/tf_binding/${SPECIES}_peaks_normalized.tsv.gz
SP_FA=$REPO/data/ref/assemblies/${SPECIES}/${SPECIES}.fa.softmasked
[[ -s "$SP_FA" ]] || SP_FA=$REPO/data/ref/assemblies/${SPECIES}/${SPECIES}.fa
SP_CS=$REPO/data/ref/assemblies/${SPECIES}/${SPECIES}.chrom.sizes

echo "=== $SPECIES ==="
extract_fa "$PEAKS" "$SP_FA" "$TMP/${SPECIES}_tf_windows.fa" "$SP_CS"
makeblastdb -in "$SP_FA" -dbtype nucl -out "$TMP/${SPECIES}_db" -parse_seqids

blastn -task megablast -query "$TMP/Ath_tf_windows.fa" -db "$TMP/${SPECIES}_db" \
  -num_threads "${SLURM_CPUS_PER_TASK}" \
  -perc_identity 70 -max_target_seqs 3 -evalue 1e-5 \
  -outfmt '6 qseqid sseqid pident length qlen slen qstart qend sstart send evalue bitscore' \
  | awk '$4>=50' \
  | gzip > "$OUT/Ath_TF_vs_${SPECIES}.tsv.gz"

blastn -task megablast -query "$TMP/${SPECIES}_tf_windows.fa" -db "$TMP/Ath_db" \
  -num_threads "${SLURM_CPUS_PER_TASK}" \
  -perc_identity 70 -max_target_seqs 3 -evalue 1e-5 \
  -outfmt '6 qseqid sseqid pident length qlen slen qstart qend sstart send evalue bitscore' \
  | awk '$4>=50' \
  | gzip > "$OUT/${SPECIES}_TF_vs_Ath.tsv.gz"

echo "$SPECIES Ath->Sp lines: $(zcat "$OUT/Ath_TF_vs_${SPECIES}.tsv.gz" | wc -l)"
echo "$SPECIES Sp->Ath lines: $(zcat "$OUT/${SPECIES}_TF_vs_Ath.tsv.gz" | wc -l)"
echo "DONE $(date -Iseconds)"
