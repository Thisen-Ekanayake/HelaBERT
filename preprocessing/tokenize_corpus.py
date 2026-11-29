#!/usr/bin/env python3
"""Tokenize the HelaBERT corpus into packed 512-token BERT windows with a leak-free train/val/test split.

Split (done on raw lines, before any windowing, so no window can contain text from two splits):
  - the file is cut into blocks of --block-lines consecutive lines (default 1,000)
  - blocks are grouped into strata of consecutive blocks; in each stratum a random subset of blocks goes to
    val and test (default 1 + 1 out of 200 = 0.5% + 0.5%), the rest to train. Strata keep the held-out data
    spread evenly over the whole file, so every source block (custom, web crawl, HPLT, NSINA, ...) is covered.
  - the corpus is already de-duplicated (normalised key), so no line appears in two splits.

Packing (per split): lines are tokenized and joined in file order into one stream, which is cut into
[CLS] + 510 tokens + [SEP] windows (RoBERTa-style full-sentence packing, no padding, no overlap). The last
partial window of each split is dropped. Masking is left to the training data collator.

Output (--out-dir): {train,val,test}.bin as raw uint16 arrays of shape (N, 512), and meta.json.
Load with: np.memmap(path, dtype=np.uint16, mode="r").reshape(-1, 512)

  python preprocessing/tokenize_corpus.py
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np
import sentencepiece as spm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPLITS = ("train", "val", "test")
A_LINES = 19_763_180  # lines 1..A_LINES of helabert_combined.txt are corpus A, the rest are new B lines


class WindowWriter:
    """Collects a token stream and writes full [CLS] x (L-2) [SEP] windows to a uint16 file."""

    def __init__(self, path, seq_len, cls_id, sep_id):
        self.path, self.tmp = path, path + ".tmp"
        self.f = open(self.tmp, "wb")
        self.body = seq_len - 2
        self.cls, self.sep = cls_id, sep_id
        self.buf, self.nbuf = [], 0
        self.windows = self.tokens = self.lines = 0
        self.tokens_a = 0

    def add(self, ids, n_lines, n_tokens_a):
        self.buf.append(ids); self.nbuf += len(ids)
        self.tokens += len(ids); self.lines += n_lines; self.tokens_a += n_tokens_a
        if self.nbuf >= self.body:
            self._flush()

    def _flush(self):
        stream = np.concatenate(self.buf); n = len(stream) // self.body
        if n:
            body = stream[: n * self.body].reshape(n, self.body)
            win = np.empty((n, self.body + 2), dtype=np.uint16)
            win[:, 0] = self.cls; win[:, 1:-1] = body; win[:, -1] = self.sep
            self.f.write(win.tobytes()); self.windows += n
        rest = stream[n * self.body:]
        self.buf, self.nbuf = [rest], len(rest)

    def close(self):
        self.f.close(); os.replace(self.tmp, self.path)
        return {"lines": self.lines, "tokens": self.tokens, "tokens_from_A": self.tokens_a,
                "tokens_from_B": self.tokens - self.tokens_a, "windows": self.windows,
                "tokens_in_windows": self.windows * self.body, "tail_tokens_dropped": self.nbuf,
                "bytes": os.path.getsize(self.path)}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=os.path.join(ROOT, "data/helabert_combined.txt"))
    ap.add_argument("--model", default=os.path.join(ROOT, "tokenizer/unigram_32000_1.0_bert.model"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data/tokenized_512"))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--block-lines", type=int, default=1000)
    ap.add_argument("--stratum-blocks", type=int, default=200)
    ap.add_argument("--val-blocks", type=int, default=1, help="val blocks per stratum")
    ap.add_argument("--test-blocks", type=int, default=1, help="test blocks per stratum")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    assert a.val_blocks + a.test_blocks < a.stratum_blocks

    sp = spm.SentencePieceProcessor(model_file=a.model)
    cls_id, sep_id, mask_id = (sp.piece_to_id(t) for t in ("[CLS]", "[SEP]", "[MASK]"))
    assert all(sp.is_control(i) for i in (cls_id, sep_id, mask_id)), "tokenizer lacks BERT control pieces"
    assert sp.get_piece_size() <= 65535, "vocab does not fit in uint16"

    os.makedirs(a.out_dir, exist_ok=True)
    writers = {s: WindowWriter(os.path.join(a.out_dir, f"{s}.bin"), a.seq_len, cls_id, sep_id) for s in SPLITS}
    rng = np.random.default_rng(a.seed)
    held = {"val": [], "test": []}
    unk = 0
    stratum_lines = a.block_lines * a.stratum_blocks
    t0 = time.time(); line_no = 0; block_no = 0

    with open(a.input, encoding="utf-8") as f:
        while True:
            lines = [l.rstrip("\n") for l in itertools.islice(f, stratum_lines)]
            if not lines:
                break
            nb = -(-len(lines) // a.block_lines)
            if nb == a.stratum_blocks:
                nv, nt = a.val_blocks, a.test_blocks
            else:  # last, partial stratum: same fractions, rounded
                nv = round(nb * a.val_blocks / a.stratum_blocks); nt = round(nb * a.test_blocks / a.stratum_blocks)
            perm = rng.permutation(nb)
            split_of = ["train"] * nb
            for b in perm[:nv]:
                split_of[b] = "val"; held["val"].append(block_no + int(b))
            for b in perm[nv:nv + nt]:
                split_of[b] = "test"; held["test"].append(block_no + int(b))

            enc = sp.encode(lines, num_threads=a.threads)
            for b in range(nb):
                lo, hi = b * a.block_lines, min((b + 1) * a.block_lines, len(lines))
                seg = enc[lo:hi]
                lens = [len(x) for x in seg]
                ids = np.fromiter(itertools.chain.from_iterable(seg), dtype=np.uint16, count=sum(lens))
                unk += int((ids == sp.unk_id()).sum())
                n_a = sum(lens[: max(0, min(hi, A_LINES - line_no) - lo)])
                writers[split_of[b]].add(ids, hi - lo, n_a)

            line_no += len(lines); block_no += nb
            el = time.time() - t0
            print(f"\r{line_no:,} lines, {block_no:,} blocks, "
                  + ", ".join(f"{s} {w.windows:,}" for s, w in writers.items())
                  + f" windows, {el:.0f}s", end="", file=sys.stderr)
    print(file=sys.stderr)

    stats = {s: w.close() for s, w in writers.items()}
    total_tok = sum(v["tokens"] for v in stats.values())
    for v in stats.values():
        v["token_share"] = round(v["tokens"] / total_tok, 5)
    meta = {
        "input": os.path.relpath(a.input, ROOT), "input_bytes": os.path.getsize(a.input),
        "tokenizer": os.path.relpath(a.model, ROOT), "tokenizer_md5": md5(a.model),
        "vocab_size": sp.get_piece_size(), "dtype": "uint16", "seq_len": a.seq_len,
        "special_ids": {"pad": sp.pad_id(), "unk": sp.unk_id(), "cls": cls_id, "sep": sep_id, "mask": mask_id},
        "format": "raw uint16, shape (windows, seq_len); each row = [CLS] + seq_len-2 tokens + [SEP], no padding",
        "packing": "lines joined in file order per split, no separator between lines, no overlap; tail dropped",
        "split": {"block_lines": a.block_lines, "stratum_blocks": a.stratum_blocks, "val_blocks": a.val_blocks,
                  "test_blocks": a.test_blocks, "seed": a.seed,
                  "note": "block k = lines [k*block_lines, (k+1)*block_lines) (0-based); unlisted blocks are train"},
        "total_lines": line_no, "total_tokens": total_tok, "unk_tokens": unk,
        "splits": stats, "held_out_blocks": held, "seconds": round(time.time() - t0),
    }
    with open(os.path.join(a.out_dir, "meta.json"), "w", encoding="utf-8") as fo:
        json.dump(meta, fo, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "held_out_blocks"}, indent=1))


if __name__ == "__main__":
    main()
