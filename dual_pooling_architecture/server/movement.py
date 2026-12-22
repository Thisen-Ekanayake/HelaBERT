#!/usr/bin/env python3
"""How far a classification head moves in fine-tuning: cosine of each head matrix with its own start, largest change of one entry in
units of the start's rms, and the bound of Proposition 1 (the sum of the learning rates over the run). From the head_move and steps
fields of lab.py's records.

Usage: movement.py v3/*.jsonl [--model helabert_small_new] [--heads A,P,B,F,V1] [--tasks sa,old,nhp,sts]"""
import argparse
import json
from collections import defaultdict

import numpy as np

LR, WARMUP = 2e-5, 0.06


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default="helabert_small_new")
    ap.add_argument("--heads", default="A,P,B,F,V1")
    ap.add_argument("--tasks", default="sa,old,nhp,sts")
    a = ap.parse_args()
    seen, cos, top, bound = set(), defaultdict(list), defaultdict(list), defaultdict(list)
    for fn in a.files:
        for line in open(fn):
            r = json.loads(line)
            key = (r["head"], r["task"], r["run"], r["seed"])
            if r["model"] != a.model or "head_move" not in r or key in seen:                # the same run again (another option) once
                continue
            seen.add(key)
            bound[r["task"]].append(LR * r["steps"] * (WARMUP / 2 + (1 - WARMUP) / 2))      # warmup and decay are both triangles
            for k, (c, change, rms) in r["head_move"].items():
                cos[r["head"], k, r["task"]].append(c)
                top[r["head"], k, r["task"]].append(change / rms if rms else np.nan)        # a matrix that starts at zero
    tasks = [t for t in a.tasks.split(",")]
    print("| head | matrix | " + " | ".join(f"{t.upper()}: cosine (largest change / rms), runs" for t in tasks) + " |")
    print("|---|---|" + "---|" * len(tasks))
    for h in a.heads.split(","):
        for k in sorted({k for hh, k, _ in cos if hh == h}):
            print(f"| {h} | {k} | " + " | ".join(
                f"{np.mean(cos[h, k, t]):.5f} ({np.mean(top[h, k, t]):.2f}), {len(cos[h, k, t])}" if cos.get((h, k, t)) else "-" for t in tasks) + " |")
    print("| bound on the change of an entry | | " + " | ".join(f"{np.mean(bound[t]):.4f}" if bound.get(t) else "-" for t in tasks) + " |")


if __name__ == "__main__":
    main()
