import argparse

import subprocess
import pandas as pd
import os
import sys

def run_command(cmd):
    """Runs a shell command and handles errors."""
    print(f"Running: {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}")
        print(e.stderr.decode())
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Prepare ChIP-seq data for training.")
    parser.add_argument("--narrowPeak", required=True, help="Path to the narrowPeak file (Positives)")
    parser.add_argument("--genome", required=True, help="Path to the genome FASTA file")
    parser.add_argument("--chrom_sizes", required=True, help="Path to the chromosome sizes file")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    
    args = parser.parse_args()

    # Temporary files
    pos_fasta = "temp_positives.fa"
    neg_bed = "temp_negatives.bed"
    neg_fasta = "temp_negatives.fa"

    # 1. Extract Positives (Actual Binding Sites)
    # bedtools getfasta -fi <genome> -bed <peaks> -fo <output>
    print("--- Step 1: Extracting Positive Sequences ---")
    run_command(f"bedtools getfasta -fi {args.genome} -bed {args.narrowPeak} -fo {pos_fasta}")

    # 2. Generate Negatives (Background)
    # bedtools shuffle -i <peaks> -g <chrom_sizes> -excl <peaks> ...
    # We exclude the peaks themselves so we don't pick a binding site as a negative
    print("--- Step 2: Generating Negative Regions ---")
    run_command(f"bedtools shuffle -i {args.narrowPeak} -g {args.chrom_sizes} -excl {args.narrowPeak} -seed {args.seed} > {neg_bed}")

    # 3. Extract Negative Sequences
    print("--- Step 3: Extracting Negative Sequences ---")
    run_command(f"bedtools getfasta -fi {args.genome} -bed {neg_bed} -fo {neg_fasta}")

    # 4. Process into CSV
    print("--- Step 4: Creating Dataset ---")
    data = []

    def load_fasta(filename, label):
        with open(filename, "r") as f:
            seq = ""
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if seq:
                        # Filter Ns
                        if "N" not in seq.upper():
                            data.append({"sequence": seq.upper(), "label": label})
                    seq = ""
                else:
                    seq += line
            # Process last sequence
            if seq and "N" not in seq.upper():
                data.append({"sequence": seq.upper(), "label": label})

    load_fasta(pos_fasta, 1)
    load_fasta(neg_fasta, 0)

    # 5. Save
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    
    print(f"Saving {len(df)} sequences to {args.output}...")
    df.to_csv(args.output, index=False)

    # Cleanup
    os.remove(pos_fasta)
    os.remove(neg_bed)
    os.remove(neg_fasta)

    print("Done!")

if __name__ == "__main__":
    main()