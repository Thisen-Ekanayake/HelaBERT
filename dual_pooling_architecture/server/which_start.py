#!/usr/bin/env python3
"""Solved (V3) or trained from the best constant (V3zerob)? The test of the prediction in ablation_plan.md 8.27: the lead of the solved head should grow with rho, the penalty
that the training recipe implies (implied_penalty.py), and choosing by rho < 40 should be at least as good as always taking either head.

    python which_start.py --glue outputs/S2 --paper v3/paper_*.jsonl [--harness outputs/M outputs/V3] [--tex FILE]

One line per cell (task, encoder, recipe) with test scores of both heads: rho, the two means, the paired difference over the runs with its 95% t-interval and p. --harness adds the
cells of small with the benchmark's fixed seed; they are listed but do not enter the correlation where the lab has the cell too. --tex writes the cells as a figure (pgfplots)."""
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


GROUPS = [("STS", ("sts",), "*, mark size=1.8pt"), ("SA, NHP, OLD", ("sa", "nhp", "old"), "square*, mark size=1.6pt"),
          ("our four single-text tasks", ("category", "source", "sentiment", "style"), "triangle*, mark size=2.3pt")]
LABEL = {"sts": "STS", "category": "category", "sentiment": "sentiment", "style": "style", "source": "source", "sa": "SA", "nhp": "NHP", "old": "OLD"}


def figure(rows, limit, path):
    """rho against the difference with its interval; the cells with a difference of 2 points or more, or with rho above 100, carry their name."""
    lo, hi = min(r[9] for r in rows), max(r[10] for r in rows)
    out = [r"\begin{tikzpicture}", r"\begin{axis}[scale only axis, width=6.3cm, height=4.4cm, xmode=log, xmin=0.1, xmax=5000, xtick={0.1,1,10,100,1000}, xticklabels={0.1,1,10,100,1000}, minor tick style={draw=none},",
           rf"  ymin={np.floor(lo) - 0.5:g}, ymax={np.ceil(hi) + 0.5:g}, ytick distance=5, axis line style={{black!25}}, axis x line*=bottom, axis y line*=left, tick style={{black!25}},",
           r"  ticklabel style={font=\scriptsize, black!65}, label style={font=\scriptsize, black!65}, xlabel={$\varrho$, implied penalty over mean eigenvalue}, ylabel={solved $-$ trained (points)}, ylabel style={yshift=-3pt},",
           r"  ymajorgrids, grid style={black!9}, legend style={draw=none, fill=none, font=\scriptsize, at={(0.02,0.98)}, anchor=north west, row sep=-1pt}, legend cell align=left,",
           r"  error bars/y dir=both, error bars/y explicit, error bars/error bar style={black!40, line width=0.5pt}, error bars/error mark=none]",
           rf"\addplot[black!45, line width=0.6pt, forget plot, error bars/y dir=none] coordinates {{(0.1,0) (5000,0)}};",
           rf"\addplot[black!55, densely dashed, line width=0.7pt, forget plot, error bars/y dir=none] coordinates {{({limit:g},{np.floor(lo) - 0.5:g}) ({limit:g},{np.ceil(hi) + 0.5:g})}};"]
    for name, tasks, mark in GROUPS:
        points = [r for r in rows if r[1] in tasks]
        if points:
            out.append(rf"\addplot[only marks, black!75, mark={mark}, mark options={{fill=black!75, draw=white, line width=0.3pt}}] coordinates {{"
                       + " ".join(f"({r[0]:.3g},{r[8]:.2f}) +- (0,{r[10] - r[8]:.2f})" for r in points) + rf"}}; \addlegendentry{{{name}}}")
    for r in rows:
        if r[0] > 100 or abs(r[8]) >= 2:
            out.append(rf"\node[font=\tiny, black!65, anchor=west, inner sep=3.5pt] at (axis cs:{r[0]:.3g},{r[8]:.2f}) {{{LABEL[r[1]]}{', base' if r[2] == 'base' else ''}}};")
    out += [r"\end{axis}", r"\end{tikzpicture}"]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glue", nargs="*", default=[])
    ap.add_argument("--harness", nargs="*", default=[])
    ap.add_argument("--paper", nargs="*", default=[])
    ap.add_argument("--limit", type=float, default=40)
    ap.add_argument("--tex")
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
    if a.tex and use:
        figure(use, a.limit, a.tex)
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
