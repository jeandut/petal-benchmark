#!/bin/bash
#SBATCH --job-name=fetch_of19
#SBATCH --account=fc_moilab
#SBATCH --partition=savio2
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=24:00:00
#SBATCH --output=/global/scratch/users/krishijaladi/petal-benchmark/data/logs/overnight_fetch_of19_%j.out
#SBATCH --error=/global/scratch/users/krishijaladi/petal-benchmark/data/logs/overnight_fetch_of19_%j.err

set -euo pipefail
REPO=/global/scratch/users/krishijaladi/petal-benchmark
cd "$REPO"
set -a; source "$REPO/.env"; set +a
AUTH="${JGI_TOKEN:-}"
case "$AUTH" in Bearer\ *) ;; *) [[ -n "$AUTH" ]] && AUTH="Bearer $AUTH" ;; esac
export AUTH
NPROC=${SLURM_CPUS_PER_TASK:-16}
LOG="$REPO/data/logs/overnight_run_status.md"
ANN="$REPO/data/ref/annotations"
OFIN="$REPO/data/ref/orthofinder_inputs_U19"
mkdir -p "$ANN"/{Bdi,Gma,Aof,Hvu,Spo,Pvu,Svi,Zma,Sbi} "$OFIN" \
  "$REPO/data/ref/assemblies/Sbi" "$REPO/data/logs"

echo "# Overnight fetch + OF19" > "$LOG"
echo "Started: $(date -Is)" >> "$LOG"
echo "Host: $(hostname) CPUS=$NPROC" >> "$LOG"

dl() {
  local url="$1" out="$2"
  if [[ -f "$out" && -s "$out" ]]; then echo "SKIP $out"; return 0; fi
  echo "GET $url"
  curl -sS -L --fail --retry 5 --retry-delay 10 -o "${out}.partial" --max-time 14400 "$url" \
    && mv "${out}.partial" "$out" && echo "OK $out $(wc -c <"$out")" \
    || { echo "FAIL $url" | tee -a "$REPO/data/logs/overnight_errors.txt"; rm -f "${out}.partial"; return 1; }
}

jgi_dl() {
  local id="$1" out="$2"
  if [[ -f "$out" && -s "$out" ]]; then echo "SKIP $out"; return 0; fi
  echo "JGI GET $id -> $out"
  code=$(curl -sS -L --fail --retry 3 --retry-delay 5 -H "Authorization: $AUTH" \
    -o "${out}.partial" -w '%{http_code}' --max-time 7200 \
    "https://files-download.jgi.doe.gov/download_files/${id}/") || code=curlfail
  if [[ "$code" == "200" ]]; then mv "${out}.partial" "$out"; echo "OK $out"; else
    echo "FAIL JGI $id http=$code" | tee -a "$REPO/data/logs/overnight_errors.txt"
    rm -f "${out}.partial"; return 1
  fi
}

echo "## 1. Annotation-only fetches (no FASTA)" >> "$LOG"

# Bdi Gma Pvu Svi Hvu Aof from Ensembl Plants r60; Zma AGPv4 from r42 (Lu)
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/brachypodium_distachyon/Brachypodium_distachyon.Brachypodium_distachyon_v3.0.60.gff3.gz" \
  "$ANN/Bdi/Bdi.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/brachypodium_distachyon/pep/Brachypodium_distachyon.Brachypodium_distachyon_v3.0.pep.all.fa.gz" \
  "$ANN/Bdi/Bdi.pep.all.fa.gz" || true

dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/glycine_max/Glycine_max.Glycine_max_v2.1.60.gff3.gz" \
  "$ANN/Gma/Gma.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/glycine_max/pep/Glycine_max.Glycine_max_v2.1.pep.all.fa.gz" \
  "$ANN/Gma/Gma.pep.all.fa.gz" || true

dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/phaseolus_vulgaris/Phaseolus_vulgaris.PhaVulg1_0.60.gff3.gz" \
  "$ANN/Pvu/Pvu.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/phaseolus_vulgaris/pep/Phaseolus_vulgaris.PhaVulg1_0.pep.all.fa.gz" \
  "$ANN/Pvu/Pvu.pep.all.fa.gz" || true

dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/setaria_viridis/Setaria_viridis.Setaria_viridis_v2.0.60.gff3.gz" \
  "$ANN/Svi/Svi.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/setaria_viridis/pep/Setaria_viridis.Setaria_viridis_v2.0.pep.all.fa.gz" \
  "$ANN/Svi/Svi.pep.all.fa.gz" || true

dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/hordeum_vulgare/Hordeum_vulgare.MorexV3_pseudomolecules_assembly.60.gff3.gz" \
  "$ANN/Hvu/Hvu.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/hordeum_vulgare/pep/Hordeum_vulgare.MorexV3_pseudomolecules_assembly.pep.all.fa.gz" \
  "$ANN/Hvu/Hvu.pep.all.fa.gz" || true

dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/asparagus_officinalis/Asparagus_officinalis.Aspof.V1.60.chr.gff3.gz" \
  "$ANN/Aof/Aof.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/asparagus_officinalis/pep/Asparagus_officinalis.Aspof.V1.pep.all.fa.gz" \
  "$ANN/Aof/Aof.pep.all.fa.gz" || true

# Zma: Lu used AGP_v4 — Ensembl Plants release 42
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-42/gff3/zea_mays/Zea_mays.B73_RefGen_v4.42.chr.gff3.gz" \
  "$ANN/Zma/Zma.gff3.gz" || true
dl "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-42/fasta/zea_mays/pep/Zea_mays.B73_RefGen_v4.pep.all.fa.gz" \
  "$ANN/Zma/Zma.pep.all.fa.gz" || true

# Spo: Phytozome 290 RESTORED gff + primary pep only (no fa)
jgi_dl 539f7edd0d878514c2d0e107 "$ANN/Spo/Spo.gene.gff3.gz" || true
jgi_dl 539f7ede0d878514c2d0e108 "$ANN/Spo/Spo.protein_primary.fa.gz" || true

echo "## 2. Sbi NCBIv3 (Lu-compatible; multiDAP still tape)" >> "$LOG"
SBI="$REPO/data/ref/assemblies/Sbi"
dl "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/003/195/GCF_000003195.3_Sorghum_bicolor_NCBIv3/GCF_000003195.3_Sorghum_bicolor_NCBIv3_genomic.fna.gz" \
  "$SBI/raw/Sbi_NCBIv3.fa.gz" || true
dl "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/003/195/GCF_000003195.3_Sorghum_bicolor_NCBIv3/GCF_000003195.3_Sorghum_bicolor_NCBIv3_genomic.gff.gz" \
  "$SBI/raw/Sbi_NCBIv3.gff.gz" || true
dl "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/003/195/GCF_000003195.3_Sorghum_bicolor_NCBIv3/GCF_000003195.3_Sorghum_bicolor_NCBIv3_protein.faa.gz" \
  "$SBI/raw/Sbi_NCBIv3.protein.faa.gz" || true

mkdir -p "$SBI/raw"
# Stage Sbi with Chr* headers for Lu
if [[ -s "$SBI/raw/Sbi_NCBIv3.fa.gz" ]]; then
  python3 <<'PY'
import gzip
from pathlib import Path
src=Path('data/ref/assemblies/Sbi/raw/Sbi_NCBIv3.fa.gz')
out=Path('data/ref/assemblies/Sbi/Sbi.fa')
# Keep NCBI Chr01-style names (strip to first token)
with gzip.open(src,'rt') as fin, out.open('w') as fout:
    for line in fin:
        if line.startswith('>'):
            tok=line[1:].split()[0]
            fout.write('>'+tok+'\n')
        else:
            fout.write(line)
# chrom.sizes
sizes=[]
name=None; n=0
with out.open() as fh:
    for line in fh:
        if line.startswith('>'):
            if name is not None: sizes.append((name,n))
            name=line[1:].strip(); n=0
        else:
            n+=len(line.strip())
    if name is not None: sizes.append((name,n))
Path('data/ref/assemblies/Sbi/Sbi.chrom.sizes').write_text(''.join(f'{a}\t{b}\n' for a,b in sizes))
print('Sbi.fa staged', out.stat().st_size, 'nseq', len(sizes))
PY
  gunzip -c "$SBI/raw/Sbi_NCBIv3.gff.gz" > "$SBI/Sbi.gff3" || true
fi

echo "## 3. Build primary pep OF inputs" >> "$LOG"
python3 "$REPO/scripts/build_of19_proteomes.py" 2>&1 | tee -a "$REPO/data/logs/build_of19_proteomes.log"

echo "## 4. OrthoFinder U=N" >> "$LOG"
N=$(ls "$OFIN"/*.fa 2>/dev/null | wc -l)
echo "Proteomes ready: $N" >> "$LOG"
ls -lh "$OFIN"/*.fa >> "$LOG" || true

if [[ "$N" -lt 15 ]]; then
  echo "STOP: fewer than 15 proteomes ($N); not launching OF" >> "$LOG"
  exit 2
fi

TOOLS=$REPO/tools
VENV=$TOOLS/orthofinder_venv
export PATH="$TOOLS:$TOOLS/OrthoFinder_source/scripts_of/bin:$VENV/bin:$PATH"
OUT="$REPO/data/ref/orthofinder/U19"
rm -rf "$OUT"
mkdir -p "$OUT"
START=$(date +%s)
python "$TOOLS/OrthoFinder_source/orthofinder.py" \
  -f "$OFIN" \
  -o "$OUT" \
  -t "$NPROC" -a "$NPROC" \
  -S diamond
END=$(date +%s)
ELAPSED=$(( (END-START)/60 ))
echo "OF wall_minutes=$ELAPSED" >> "$LOG"

# Find Results dir
RES=$(find "$OUT" -maxdepth 2 -type d -name 'Orthogroups' | head -1)
if [[ -z "$RES" ]]; then
  echo "STOP: no Orthogroups dir" >> "$LOG"
  exit 3
fi
OGDIR=$(dirname "$RES")
SCO="$RES/Orthogroups_SingleCopyOrthologues.txt"
NOG=$(wc -l < "$RES/Orthogroups.tsv")
NSCO=$(wc -l < "$SCO")
BASE=7442
PCT=$(python3 -c "print(round(100.0*$NSCO/$BASE,1))")
echo "OGs=$NOG SCO=$NSCO baseline_SCO=$BASE pct=$PCT%" >> "$LOG"
echo "Results: $OGDIR" >> "$LOG"

# GATE
python3 - <<PY
sco=$NSCO
base=$BASE
ok = sco >= 2000 and sco >= 0.25*base
open('$LOG','a').write(f"SCO_GATE={'PASS' if ok else 'FAIL'} sco={sco} base={base}\\n")
raise SystemExit(0 if ok else 4)
PY
GATE=$?
if [[ $GATE -ne 0 ]]; then
  echo "SCO GATE FAILED — stop axes; fallback clade-split+RBH" >> "$LOG"
  exit 4
fi

echo "SCO GATE PASS — continue axes/ingest in companion script" >> "$LOG"
echo "Finished OF: $(date -Is)" >> "$LOG"
# Kick post-OF pipeline
bash "$REPO/scripts/overnight_post_of.sh" "$OGDIR" 2>&1 | tee -a "$REPO/data/logs/overnight_post_of.log"
echo "All done: $(date -Is)" >> "$LOG"
