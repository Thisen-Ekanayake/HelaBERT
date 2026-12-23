#!/usr/bin/env python3
"""Solved (V3) or trained from the best constant (V3zerob)? The test of the prediction in ablation_plan.md 8.27: the lead of the solved head should grow with rho, the penalty
that the training recipe implies (implied_penalty.py), and choosing by rho < 40 should be at least as good as always taking either head.

    python which_start.py --glue outputs/S2 --paper v3/paper_*.jsonl [--harness outputs/M outputs/V3] [--tex FILE]

One line per cell (task, encoder, recipe) with test scores of both heads: rho, the two means, the paired difference over the runs with its 95% t-interval and p. --harness adds the
cells of small with the benchmark's fixed seed; they are listed but do not enter the correlation where the lab has the cell too."""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy import stats

from bootstrap import t_test
from summarize import read, runs_by_index

MODEL = {"helabert_small_new": "small", "helabert_base": "base"}


def cells(a):
    """{(task, encoder, recipe): (source, {run: V3}, {run: V3zerob})}"""
    out = {}
    for source, folders in (("lab", a.glue), ("harness", a.harness)):
        for (model, task), heads in (read(folders) if folders else {}).items():
            for end, recipe in (("", "benchmark"), ("_n250", "250 rows, 500 steps"), ("_n1000", "1000 rows, 500 steps")):
                pair = [heads.get(h + end) for h in ("head_V3", "head_V3zerob")]
                if model in MODEL and all(pair):
                    out[task, MODEL[model], recipe, source] = tuple(runs_by_index(x[0]) for x in pair)
    P = defaultdict(lambda: defaultdict(dict))
    for r in (json.loads(x) for f in a.paper for x in open(f)):
        task, _, kind = r["task"].partition(":")
        if kind in ("paper", "paper-e1") and r["head"] in ("V3", "V3zerob") and r["model"] in MODEL:
            P[task, MODEL[r["model"]], "paper, one epoch" if kind[5:] else "paper, all epochs", "lab"][r["head"]][r["run"]] = 100 * r["last"]
    out.update({k: (v["V3"], v["V3zerob"]) for k, v in P.items() if len(v) == 2})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glue", nargs="*", default=[])
    ap.add_argument("--harness", nargs="*", default=[])
    ap.add_argument("--paper", nargs="*", default=[])
    ap.add_argument("--limit", type=float, default=40)
    a = ap.parse_args()
    from implied_penalty import table
    rho = {(r["task"], r["encoder"], r["recipe"]): r["rho"] for r in table()}
    rows = []
    for (task, enc, recipe, source), (v3, zero) in cells(a).items():
        runs = sorted(set(v3) & set(zero))
        if len(runs) > 1:
            m, lo, hi, p = t_test([v3[i] - zero[i] for i in runs])
            rows.append((rho[task, enc, recipe], task, enc, recipe, source, len(runs), np.mean([v3[i] for i in runs]), np.mean([zero[i] for i in runs]), m, lo, hi, p))
    rows.sort(key=lambda r: (r[0], r[1:5]))
    print("| rho | task | encoder | recipe | trainer | runs | solved (v3) | trained from the best constant | difference | 95% | p (t) |\n|" + "---|" * 11)
    for r in rows:
        print(f"| {r[0]:.3g} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]:.2f} | {r[7]:.2f} | {r[8]:+.2f} | [{r[9]:+.2f}, {r[10]:+.2f}] | {r[11]:.4f} |")
    lab = {r[1:4] for r in rows if r[4] == "lab"}
    use = [r for r in rows if r[4] == "lab" or r[1:4] not in lab]
    if len(use) < 3:
        return
    x, d, s, z = (np.array([r[i] for r in use]) for i in (0, 8, 6, 7))
    c = stats.spearmanr(x, d)
    print(f"\n{len(use)} cells (the lab runs where both trainers have a cell). Rank correlation of rho with the difference: {c[0]:+.2f} (p {c[1]:.4f}).")
    rule = np.where(x < a.limit, z, s)
    print(f"Mean over the cells: always solved {s.mean():.2f}, always trained {z.mean():.2f}, solved if rho > {a.limit:g} {rule.mean():.2f}, the better one in every cell {np.maximum(s, z).mean():.2f}.")
    mids = np.sqrt(np.unique(x)[1:] * np.unique(x)[:-1])
    best = max(mids, key=lambda t: np.where(x < t, z, s).mean())
    print(f"Afterwards (not a test): the best limit for these cells is {best:.3g}, with {np.where(x < best, z, s).mean():.2f}.")


if __name__ == "__main__":
    main()
