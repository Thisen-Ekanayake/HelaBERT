import random

INPUT_FILE = "combined.txt"        # Path to large Sinhala dataset
OUTPUT_FILE = "ppl_40k.txt"     # Output file
NUM_SAMPLES = 40000             # Target sample size
SEED = 42                       # For reproducibility

MIN_TOKENS = 5                  # Remove very short lines
MAX_TOKENS = 200                # Remove very long lines

def reservoir_sample_filtered(input_path, output_path, k, seed=None):
    if seed is not None:
        random.seed(seed)

    reservoir = []
    total_seen = 0
    total_kept_candidates = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f):
            total_seen += 1
            line = line.strip()

            if not line:
                continue

            token_count = len(line.split())

            if token_count < MIN_TOKENS or token_count > MAX_TOKENS:
                continue

            total_kept_candidates += 1

            if len(reservoir) < k:
                reservoir.append(line)
            else:
                j = random.randint(0, total_kept_candidates - 1)
                if j < k:
                    reservoir[j] = line

            if total_seen % 1_000_000 == 0:
                print(f"Processed {total_seen:,} lines...")

    print("\nFiltering + sampling complete.")
    print(f"Total lines read: {total_seen:,}")
    print(f"Valid candidate lines: {total_kept_candidates:,}")
    print(f"Sampled lines: {len(reservoir):,}")

    # Final shuffle for randomness
    random.shuffle(reservoir)

    with open(output_path, "w", encoding="utf-8") as out:
        for sentence in reservoir:
            out.write(sentence + "\n")

    print(f"\nSaved dataset to: {output_path}")

if __name__ == "__main__":
    reservoir_sample_filtered(INPUT_FILE, OUTPUT_FILE, NUM_SAMPLES, SEED)