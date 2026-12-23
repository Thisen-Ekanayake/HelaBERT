#!/usr/bin/env python3
"""Test macro F1 after every epoch of the runs of lab.py --paper: a Markdown table and, with --tex, a pgfplots figure (one panel per task).

    python curves.py v3/paper*.jsonl [--model helabert_small_new] [--heads V3 A V1] [--tex FILE]

Mean over the seeds that every shown head has. Epoch 0 is the solved head on the encoder before any fine-tuning; heads with a random start have no
such point. The figure needs \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots} \\pgfplotsset{compat=1.17}."""
import argparse
import json
from collections import defaultdict

import numpy as np

TASKS = {"category": "News category", "source": "News source", "sentiment": "Sentiment", "style": "Writing style"}
NAMES = {"V3": "dual pooling, solved (ours)", "A": "standard head", "V1": "dual pooling, published", "P": "default head", "F": "dual pooling v2.1",
         "A@50": "standard head, 50x rate", "P@50": "default head, 50x rate"}
# colour-blind safe for every pair (checked), and a mark of its own for print without colour
STYLE = {"V3": ("257DE0", "*"), "A": ("F47230", "square*"), "V1": ("00B894", "triangle*")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default="helabert_small_new")
    ap.add_argument("--heads", nargs="+", default=["V3", "A", "V1"])
    ap.add_argument("--tex")
    a = ap.parse_args()
    runs = defaultdict(lambda: defaultdict(dict))                               # task -> head -> run -> curve
    for fn in a.files:
        for r in map(json.loads, open(fn)):
            task, _, mode = r["task"].partition(":")
            if mode == "paper" and r["model"] == a.model:
                runs[task][r["head"]][r["run"]] = r["curve"]
    panels = {}
    for t in TASKS:
        heads = [h for h in a.heads if h in runs[t]]
        if not heads:
            continue
        seeds = sorted(set.intersection(*(set(runs[t][h]) for h in heads)))
        per = min(s for h in heads for s, _ in runs[t][h][seeds[0]] if s)       # optimiser steps in an epoch
        panels[t] = {h: [(round(s / per), 100 * np.mean([runs[t][h][i][k][1] for i in seeds]))
                         for k, (s, _) in enumerate(runs[t][h][seeds[0]])] for h in heads}
        last = max(e for c in panels[t].values() for e, _ in c)
        print(f"\n**{TASKS[t]}** ({len(seeds)} seeds)\n\n| head | " + " | ".join(map(str, range(last + 1))) + " |\n|" + "---|" * (last + 2))
        for h, c in panels[t].items():
            c = dict(c)
            print(f"| {NAMES.get(h, h)} | " + " | ".join(f"{c[e]:.2f}" if e in c else "-" for e in range(last + 1)) + " |")
    if not a.tex or not panels:
        return
    wide = (15.8 - 1.1 - 0.9 * (len(panels) - 1)) / len(panels)                  # cm per panel, for a text width of 16 cm
    out = [r"\begin{tikzpicture}"]
    out += [rf"\definecolor{{dp{h}}}{{HTML}}{{{STYLE[h][0]}}}" for h in a.heads]
    out += [r"\begin{groupplot}[group style={group size=" + f"{len(panels)} by 1" + r", horizontal sep=0.9cm}, scale only axis, width=" + f"{min(wide, 4.2):.2f}" + r"cm, height=2.7cm,",
            r"  axis line style={black!25}, axis x line*=bottom, axis y line*=left, tick style={black!25}, ticklabel style={font=\scriptsize, black!65},",
            r"  title style={font=\small, yshift=-3pt}, xlabel={epoch}, xlabel style={font=\scriptsize, black!65, yshift=3pt}, ymajorgrids, grid style={black!9},",
            r"  every axis plot/.append style={line width=1pt, line join=round},",
            r"  legend style={draw=none, fill=none, font=\small, legend columns=-1, reverse legend, /tikz/every even column/.append style={column sep=0.5cm}}]"]
    for n, (t, heads) in enumerate(panels.items()):
        v = [y for c in heads.values() for _, y in c]
        lo, hi = min(v), max(v)
        step = next(s for s in (.5, 1, 2, 5, 10, 20) if (hi - lo) / s <= 5)
        last = max(e for c in heads.values() for e, _ in c)
        out.append(rf"\nextgroupplot[title={{\strut {TASKS[t]}}}, xmin=-0.02*{last}, xmax=1.02*{last}, xtick={{0,{','.join(map(str, range(1 if last < 7 else 2, last + 1, 1 if last < 7 else 2)))}}},"
                   + rf" ymin={step * np.floor(lo / step):g}, ymax={step * np.ceil(hi / step):g}, ytick distance={step:g}"
                   + (r", ylabel={test macro $F_1$}, ylabel style={font=\scriptsize, black!65, yshift=-4pt}, legend to name=dpcurves" if n == 0 else "") + "]")
        for h in reversed(a.heads):                                             # ours is drawn last, on top
            if h in heads:
                pts = " ".join(f"({e},{y:.2f})" for e, y in heads[h])
                out.append(rf"\addplot[dp{h}, mark={STYLE[h][1]}, mark size={'2.1' if 'tri' in STYLE[h][1] else '1.5'}pt, mark options={{fill=dp{h}, draw=white, line width=0.35pt}}] coordinates {{{pts}}};"
                           + (rf" \addlegendentry{{{NAMES[h]}}}" if n == 0 else ""))
    out += [r"\end{groupplot}", r"\path (group c1r1.north west) -- node[above=0.55cm] {\pgfplotslegendfromname{dpcurves}} (group c" + f"{len(panels)}" + r"r1.north east);",
            r"\end{tikzpicture}"]
    with open(a.tex, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
