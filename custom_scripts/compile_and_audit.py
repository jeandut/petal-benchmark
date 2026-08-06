import pandas as pd
import subprocess
import glob
import os

species_list = ["Aal", "Aha", "Ath", "Bna", "Chi", "Cru", "Csa", "Esa", "Sir", "Spa", "Tar"]

def read_fasta(file_path):
    seqs = []
    with open(file_path, 'r') as f:
        seq = ""
        for line in f:
            if line.startswith(">"):
                if seq: seqs.append(seq.upper())
                seq = ""
            else:
                seq += line.strip()
        if seq: seqs.append(seq.upper())
    return seqs

for sp in species_list:
    print(f"\n========================================")
    print(f"🔬 AUDITING & COMPILING: {sp}")
    
    safe_peaks_file = f"{sp}_safe_peaks.narrowPeak"
    
    # Check if the file actually exists before trying to read it
    if not os.path.exists(safe_peaks_file):
        print(f"⚠️ SKIPPING {sp}: Could not find {safe_peaks_file}. Check if raw data exists.")
        continue
        
    # 1. Force Positive Peaks to EXACTLY 512bp centered on summit
    pos_peaks = pd.read_csv(safe_peaks_file, sep='\t', header=None)
    pos_512 = []
    for _, row in pos_peaks.iterrows():
        chrom, start, end = row[0], row[1], row[2]
        center = (start + row[9]) if (len(row) > 9 and row[9] != -1) else ((start + end) // 2)
        pos_512.append([chrom, center - 256, center + 256])
    
    pd.DataFrame(pos_512).to_csv(f"{sp}_positives_512.bed", sep='\t', header=False, index=False)
    
    # 2. Find BPNet Negative Bed File
    neg_bed_files = glob.glob(f"{sp}_V3_Strict512*.bed")
    if not neg_bed_files:
        print(f"⚠️ SKIPPING {sp}: Could not find BPNet output bed file.")
        continue
    neg_bed = neg_bed_files[0]
    
    # 3. Extract actual DNA sequences using bedtools
    subprocess.run(f"bedtools getfasta -fi my_genomes/{sp}.fa -bed {sp}_positives_512.bed -fo {sp}_pos.fa", shell=True, stderr=subprocess.DEVNULL)
    subprocess.run(f"bedtools getfasta -fi my_genomes/{sp}.fa -bed {neg_bed} -fo {sp}_neg.fa", shell=True, stderr=subprocess.DEVNULL)
    
    # 4. Read the Sequences
    pos_seqs = read_fasta(f"{sp}_pos.fa")
    neg_seqs = read_fasta(f"{sp}_neg.fa")
    
    # 5. THE STRICT AUDIT (Filter out bad lengths and 'N's)
    clean_pos = [seq for seq in pos_seqs if len(seq) == 512 and 'N' not in seq]
    clean_neg = [seq for seq in neg_seqs if len(seq) == 512 and 'N' not in seq]
    
    # 6. Balance the dataset (1:1 Ratio)
    min_count = min(len(clean_pos), len(clean_neg))
    if min_count == 0:
        print(f"⚠️ SKIPPING {sp}: 0 valid sequences found after filtering.")
        continue
        
    clean_pos = clean_pos[:min_count]
    clean_neg = clean_neg[:min_count]
    
    # 7. Compile Final CSV
    df_pos = pd.DataFrame({"sequence": clean_pos, "label": 1})
    df_neg = pd.DataFrame({"sequence": clean_neg, "label": 0})
    df_final = pd.concat([df_pos, df_neg]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    final_csv = f"{sp}_Dataset_V3_Strict512.csv"
    df_final.to_csv(final_csv, index=False)
    
    # 8. Print Audit Report
    print(f"✅ Exact 512bp check: PASSED")
    print(f"✅ 'N' base leakage check: PASSED (0 sequences contain 'N')")
    print(f"✅ Perfectly Balanced: {min_count} Positives | {min_count} Negatives")
    print(f"💾 Saved pristine dataset to: {final_csv}")

print("\n🎉 ALL AVAILABLE SPECIES AUDITED AND COMPILED SUCCESSFULLY!")
