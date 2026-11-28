import sentencepiece as spm
from tqdm import tqdm
import os

TOKENIZER_MODEL = "tokenizer/unigram_32000_0.9995.model"
INPUT_TXT = "combined.txt"

assert os.path.exists(TOKENIZER_MODEL), f"Tokenizer not found: {TOKENIZER_MODEL}"
assert os.path.exists(INPUT_TXT), f"Text file not found: {INPUT_TXT}"

sp = spm.SentencePieceProcessor()
sp.load(TOKENIZER_MODEL)

# Count lines first for the progress bar
print("Counting lines...")
with open(INPUT_TXT, "r", encoding="utf-8") as f:
    total_lines = sum(1 for _ in f)
print(f"Total lines: {total_lines:,}\n")

total_tokens = 0
total_chars = 0

with open(INPUT_TXT, "r", encoding="utf-8") as f:
    for line in tqdm(f, total=total_lines, desc="Tokenizing"):
        line = line.strip()
        if line:
            total_tokens += len(sp.encode(line, out_type=int)) + 1  # +1 for EOS (matches your tokenizer script)
            total_chars += len(line)

print(f"\n{'='*45}")
print(f"  Total lines          : {total_lines:>15,}")
print(f"  Total characters     : {total_chars:>15,}")
print(f"  Total tokens (w/ EOS): {total_tokens:>15,}")
print(f"  Avg tokens/line      : {total_tokens / total_lines:>15.1f}")
print(f"  Avg chars/token      : {total_chars / total_tokens:>15.2f}")
print(f"{'='*45}")

# Compare to the .pt file count
PT_TOKENS = 1_901_128_463  # non-padding tokens from count_tokens.py
print(f"\n  .pt non-pad tokens   : {PT_TOKENS:>15,}")
print(f"  Difference           : {total_tokens - PT_TOKENS:>+15,}")
print(f"  (Difference due to sliding window overlap, STRIDE=128)")
print(f"{'='*45}")