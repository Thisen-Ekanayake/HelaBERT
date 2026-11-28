import glob
import torch
from tqdm import tqdm

CHUNK_DIR = "tokenized_chunks"
MAX_FILES = 800

files = sorted(glob.glob(f"{CHUNK_DIR}/*.pt"))[:MAX_FILES]

assert len(files) > 0, f"No .pt files found in {CHUNK_DIR}"
print(f"Found {len(files)} files to process...\n")

total_tokens = 0
total_non_pad_tokens = 0
total_samples = 0

for file in tqdm(files, desc="Counting tokens"):
    data = torch.load(file, weights_only=True)
    for sample in data:
        ids = sample["input_ids"]
        mask = sample["attention_mask"]
        total_tokens += ids.numel()
        total_non_pad_tokens += mask.sum().item()
        total_samples += 1

print(f"\n{'='*45}")
print(f"  Files processed      : {len(files):>15,}")
print(f"  Total samples        : {total_samples:>15,}")
print(f"  Total tokens (w/ pad): {total_tokens:>15,}")
print(f"  Non-padding tokens   : {total_non_pad_tokens:>15,}")
print(f"  Padding tokens       : {total_tokens - total_non_pad_tokens:>15,}")
print(f"  Avg tokens/sample    : {total_tokens / total_samples:>15.1f}")
print(f"{'='*45}")