#!/usr/bin/env python3
"""Concatenate cleaned one-line-per-sample corpora with cross-corpus de-duplication.

Inputs are read in the given order; a line is kept only the first time its normalised key
(Sinhala letters + digits, same key as clean_data_txt.py) is seen, so earlier inputs take priority.
Inputs are only read, never modified.

  python preprocessing/combine_corpora.py data/data_clean.txt data/sinhala-1.5B_clean.txt \
      --output data/helabert_combined.txt
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_data_txt as C  # noqa: E402


def chunk(task):
    path, s, e = task
    lines = [l for l in C.read_chunk(path, s, e) if l.strip()]
    return lines, [C.norm_key(l) for l in lines]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    assert os.path.abspath(a.output) not in map(os.path.abspath, a.inputs), "refusing to overwrite an input"
    seen, stats, t0 = set(), {}, time.time()
    tmp = a.output + ".tmp"
    with mp.get_context("fork").Pool(a.workers) as pool, open(tmp, "w", encoding="utf-8") as fo:
        for path in a.inputs:
            size = os.path.getsize(path); b = list(range(0, size, 64 << 20)) + [size]
            n_in = n_out = 0
            for k, (lines, keys) in enumerate(pool.imap(chunk, [(path, s, e) for s, e in zip(b[:-1], b[1:])]), 1):
                buf = []
                for l, key in zip(lines, keys):
                    n_in += 1
                    if key in seen:
                        continue
                    seen.add(key); buf.append(l)
                n_out += len(buf)
                if buf:
                    fo.write("\n".join(buf) + "\n")
                print(f"\r{path}: {k}/{len(b) - 1} chunks, kept {n_out:,}/{n_in:,}", end="", file=sys.stderr)
            print(file=sys.stderr)
            stats[path] = {"lines_in": n_in, "kept": n_out, "duplicates_dropped": n_in - n_out}
    os.replace(tmp, a.output)
    out = {"output": a.output, "lines_out": sum(v["kept"] for v in stats.values()), "inputs": stats,
           "seconds": round(time.time() - t0)}
    with open(a.output + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
