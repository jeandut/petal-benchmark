import argparse
import subprocess
import pandas as pd
import os
import sys
import uuid

def run_cmd(cmd):
    print(f"Running: {cmd}", flush=True)
    try:
        subprocess.run(cmd, shell=True, check=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}\n{e.stderr.decode()}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peaks", required=True)
    parser.add_argument("--genome", required=True)
    parser.add_argument("--chrom_sizes", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    uid = str(uuid.uuid4())[:8]
    fixed_pos_bed = f"tmp_pos_{uid}.bed"
    rand_bed = f"tmp_rand_{uid}.bed"
    neg_cand_bed = f"tmp_neg_cands_{uid}.bed"
    pos_fa = f"tmp_pos_{uid}.fa"
    neg_fa = f"tmp_neg_{uid}.fa"

    print("1. Standardizing positive peaks to exactly 512bp...", flush=True)
    try:
        peaks = pd.read_csv(args.peaks, sep='\t', header=None, usecols=[0, 1, 2])
        peaks['center'] = (peaks[1] + peaks[2]) // 2
        peaks['start'] = peaks['center'] - 256
        peaks['end'] = peaks['center'] + 256
        peaks = peaks[peaks['start'] >= 0]
        peaks[[0, 'start', 'end']].to_csv(fixed_pos_bed, sep='\t', header=False, index=False)
        num_pos = len(peaks)
    except Exception as e:
        print(f"Failed to process peaks: {e}")
        sys.exit(1)

    print("2. Generating exact 512bp negative background...", flush=True)
    run_cmd(f"bedtools random -g {args.chrom_sizes} -l 512 -n {num_pos * 10} > {rand_bed}")
    run_cmd(f"bedtools intersect -v -a {rand_bed} -b {args.peaks} > {neg_cand_bed}")

    print("3. Extracting perfectly uniform FASTA sequences...", flush=True)
    run_cmd(f"bedtools getfasta -fi {args.genome} -bed {fixed_pos_bed} -fo {pos_fa}")
    run_cmd(f"bedtools getfasta -fi {args.genome} -bed {neg_cand_bed} -fo {neg_fa}")

    def load_calc_gc(fname, label):
        seqs, gcs = [], []
        with open(fname, 'r') as f:
            seq = ""
            for line in f:
                if line.startswith(">"):
                    if seq and "N" not in seq.upper() and len(seq) == 512:
                        seqs.append(seq)
                        gcs.append((seq.count('G') + seq.count('C')) / 512.0)
                    seq = ""
                else:
                    seq += line.strip().upper()
            if seq and "N" not in seq.upper() and len(seq) == 512:
                seqs.append(seq)
                gcs.append((seq.count('G') + seq.count('C')) / 512.0)
        return pd.DataFrame({'sequence': seqs, 'label': label, 'gc': gcs})

    print("4. Calculating GC content...", flush=True)
    pos_df = load_calc_gc(pos_fa, 1)
    neg_df = load_calc_gc(neg_fa, 0)

    print("5. Matching GC profiles...", flush=True)
    pos_df = pos_df.sort_values('gc').reset_index(drop=True)
    neg_df = neg_df.sort_values('gc').reset_index(drop=True)

    matched_neg = pd.merge_asof(pos_df[['gc']], neg_df, on='gc', direction='nearest')
    matched_neg['label'] = 0

    print("6. Finalizing dataset...", flush=True)
    final_df = pd.concat([pos_df[['sequence', 'label']], matched_neg[['sequence', 'label']]])
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    final_df.to_csv(args.output, index=False)
    print(f"SUCCESS: Saved {len(final_df)} strictly 512bp sequences to {args.output}", flush=True)

    for f in [fixed_pos_bed, rand_bed, neg_cand_bed, pos_fa, neg_fa]:
        if os.path.exists(f): os.remove(f)

if __name__ == "__main__":
    main()
