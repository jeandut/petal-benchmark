import sys
import pandas as pd

sp = sys.argv[1]
chrom_sizes = pd.read_csv(f"{sp}.chrom.sizes", sep='\t', header=None, index_col=0).to_dict()[1]
peaks = pd.read_csv(f"{sp}_master_peaks.narrowPeak", sep='\t', header=None)

valid_mask = []
for i, row in peaks.iterrows():
    chrom = row[0]
    start = row[1]
    end = row[2]
    
    # RUTHLESS FILTER: If the peak itself is within 1000bp of the edge, kill it.
    if chrom in chrom_sizes and start > 1000 and end < (chrom_sizes[chrom] - 1000):
        valid_mask.append(True)
    else:
        valid_mask.append(False)

peaks[valid_mask].to_csv(f"{sp}_safe_peaks.narrowPeak", sep='\t', header=False, index=False)
print(f"[{sp}] Kept {sum(valid_mask)} peaks. Nuked {len(peaks) - sum(valid_mask)} edge-cases.")
