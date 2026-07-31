#!/usr/bin/env bash
# Baumgart 10-plant species mappings for PETAL c-score datasets:
# Aly -> Arabidopsis_lyrata_MN47
# Bol -> Brassica_oleracea_TO1000DH3
# Fve -> Fragaria_vesca_Hawaii-4-F7
# Osa -> Oryza_sativa_Nipponbare
# Ptr -> Populus_trichocarpa_Nisqually-1
# Sly -> Solanum_lycopersicum_Heinz-1706-BG
# Stu -> Solanum_tuberosum_DM_1-3-516-R44
# Sbi -> Sorghum_bicolor_RTx430

set -u
set -o pipefail

source "$(dirname "${BASH_SOURCE[0]}")/savio_env.sh"
GENOME_DIR="${REPO_ROOT}/my_genomes"
CHROM_SIZES_DIR="${REPO_ROOT}/chrom_sizes"
BEDTOOLS="${REPO_ROOT}/bedtools"
LOG_DIR="${REPO_ROOT}/logs"

mkdir -p "$GENOME_DIR" "$CHROM_SIZES_DIR" "$LOG_DIR"

make_fai_with_python() {
  local fasta="$1"
  python3 - "$fasta" <<'PY'
import sys
from pathlib import Path

fasta = Path(sys.argv[1])
fai = Path(str(fasta) + ".fai")

records = []
with fasta.open("rb") as handle:
    name = None
    length = 0
    seq_offset = None
    line_bases = None
    line_width = None

    while True:
        offset = handle.tell()
        line = handle.readline()
        if not line:
            break
        if line.startswith(b">"):
            if name is not None:
                records.append((name, length, seq_offset, line_bases, line_width))
            name = line[1:].strip().split()[0].decode("utf-8")
            length = 0
            seq_offset = None
            line_bases = None
            line_width = None
            continue

        stripped = line.rstrip(b"\r\n")
        if seq_offset is None:
            seq_offset = offset
            line_bases = len(stripped)
            line_width = len(line)
        length += len(stripped)

    if name is not None:
        records.append((name, length, seq_offset, line_bases, line_width))

with fai.open("w", encoding="utf-8") as out:
    for rec in records:
        out.write("\t".join(str(value) for value in rec) + "\n")
PY
}

index_fasta() {
  local fasta="$1"

  echo "Indexing ${fasta}"
  if "$BEDTOOLS" faidx "$fasta"; then
    return 0
  fi

  echo "WARNING: ${BEDTOOLS} faidx is unavailable on this bedtools build; trying samtools faidx."
  if command -v samtools >/dev/null 2>&1; then
    if samtools faidx "$fasta"; then
      return 0
    fi
  fi

  echo "WARNING: samtools faidx unavailable or failed; writing .fai with Python fallback."
  make_fai_with_python "$fasta"
}

download_one() {
  local code="$1"
  local url="$2"
  local fasta="${GENOME_DIR}/${code}.fa"
  local gz="${fasta}.gz"
  local fai="${fasta}.fai"
  local chrom_sizes="${CHROM_SIZES_DIR}/${code}.chrom.sizes"

  echo "========== ${code} =========="

  if [[ -f "$fasta" ]]; then
    echo "${fasta} already exists; skipping download."
  else
    rm -f "$gz"
    echo "Downloading ${url}"
    if ! wget --progress=bar:force:noscroll -O "$gz" "$url"; then
      echo "FAILED ${code}: download failed"
      rm -f "$gz"
      return 1
    fi

    echo "Decompressing ${gz}"
    if ! gunzip "$gz"; then
      echo "FAILED ${code}: gunzip failed"
      return 1
    fi
  fi

  if [[ ! -f "$fai" ]]; then
    if ! index_fasta "$fasta"; then
      echo "FAILED ${code}: indexing failed"
      return 1
    fi
  else
    echo "${fai} already exists; skipping indexing."
  fi

  if [[ -f "$fai" ]]; then
    cut -f1,2 "$fai" > "$chrom_sizes"
  fi

  if [[ -f "$fasta" && -f "$fai" && -s "$chrom_sizes" ]]; then
    echo "DONE ${code}"
    return 0
  fi

  echo "FAILED ${code}: missing ${fasta}, ${fai}, or ${chrom_sizes}"
  return 1
}

declare -a GENOMES=(
  "Aly|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/arabidopsis_lyrata/dna/Arabidopsis_lyrata.v.1.0.dna.toplevel.fa.gz"
  "Bol|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/brassica_oleracea/dna/Brassica_oleracea.BOL.dna.toplevel.fa.gz"
  "Fve|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/fragaria_vesca/dna/Fragaria_vesca.Fragaria_vesca_v4.0.a2.dna.toplevel.fa.gz"
  "Osa|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/oryza_sativa/dna/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz"
  "Ptr|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/populus_trichocarpa/dna/Populus_trichocarpa.Pop_tri_v4.dna.toplevel.fa.gz"
  "Sly|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/solanum_lycopersicum/dna/Solanum_lycopersicum.SL3.0.dna.toplevel.fa.gz"
  "Stu|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/solanum_tuberosum/dna/Solanum_tuberosum.SolTub_3.0.dna.toplevel.fa.gz"
  "Sbi|https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/sorghum_bicolor/dna/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz"
)

failures=0
for genome in "${GENOMES[@]}"; do
  code="${genome%%|*}"
  url="${genome#*|}"
  if ! download_one "$code" "$url"; then
    failures=$((failures + 1))
  fi
done

if [[ "$failures" -gt 0 ]]; then
  echo "Completed with ${failures} failed genome(s)."
  exit 1
fi

echo "All genome downloads completed successfully."
