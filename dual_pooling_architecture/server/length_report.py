#!/usr/bin/env python3
"""How long does a trained head need to catch up? (ablation_plan.md 8.15), from runs of lab.py --steps N --lr X --test.

    python length_report.py v3/lr_sts*.jsonl v3/len_*.jsonl [--task sts] [--ref V3] [--vs A P] [--tex FILE]

For every head and length: the learning rate with the best mean dev score, and dev / test at this rate (x100, mean over the dev splits). Then ref - other
at the same length, and ref after the shortest training - other after N steps: paired by split, mean, 95% t-interval, wins, p, Holm over the lengths.
--tex writes a pgfplots figure of the test scores of the first model (needs \\usepackage{pgfplots} \\pgfplotsset{compat=1.17})."""
import argparse
import json
import re
from collections import defaultdict

import numpy as np

from bootstrap import fmt_p, holm
from curves import NAMES as LEGEND
from paper_report import MODELS, NAMES, corrected_t

# as in curves.py; the violet of the default head was checked against both for colour-blind readers
STYLE = {"V3": ("257DE0", "*", 1.8), "A": ("F47230", "square*", 1.7), "P": ("4A3AA7", "diamond*", 2.4)}


def figure(points, ref):
    """points: head -> {steps: test score}. One panel, as wide as a text column; the dotted line is ref after the shortest training."""
    steps = sorted({n for c in points.values() for n in c})
    v = [y for c in points.values() for y in c.values()]
    out = [r"\begin{tikzpicture}"] + [rf"\definecolor{{dp{h}}}{{HTML}}{{{STYLE[h][0]}}}" for h in points]
    out += [r"\begin{axis}[scale only axis, width=6.3cm, height=4cm, xmode=log, log basis x=2, xmin=" + f"{steps[0] * .9:g}, xmax={steps[-1] * 1.11:g},",
            "  xtick={" + ",".join(map(str, steps)) + "}, xticklabels={" + ",".join(f"{{{n:,}}}".replace(",", "{,}") for n in steps) + "}, minor tick style={draw=none},",
            rf"  ymin={2 * np.floor(min(v) / 2):g}, ymax={2 * np.ceil(max(v) / 2):g}, ytick distance=2, axis line style={{black!25}}, axis x line*=bottom, axis y line*=left,",
            r"  tick style={black!25}, ticklabel style={font=\scriptsize, black!65}, label style={font=\scriptsize, black!65}, xlabel={training steps}, ylabel={test Spearman's $\rho$},",
            r"  ymajorgrids, grid style={black!9}, every axis plot/.append style={line width=1pt, line join=round},",
            r"  legend style={draw=none, fill=white, font=\scriptsize, at={(1,0.02)}, anchor=south east, row sep=-1pt}, legend cell align=left, reverse legend]"]
    if ref in points:
        out.append(rf"\addplot[black!45, dotted, line width=0.7pt, forget plot] coordinates {{({steps[0]},{points[ref][steps[0]]:.2f}) ({steps[-1]},{points[ref][steps[0]]:.2f})}};")
    for h, c in points.items():                                                 # ref comes last and is drawn on top
        _, mark, size = STYLE[h]
        out.append(rf"\addplot[dp{h}, mark={mark}, mark size={size}pt, mark options={{fill=dp{h}, draw=white, line width=0.35pt}}] coordinates {{"
                   + " ".join(f"({n},{y:.2f})" for n, y in sorted(c.items())) + rf"}}; \addlegendentry{{{LEGEND[h]}}}")
    return "\n".join(out + [r"\end{axis}", r"\end{tikzpicture}"]) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--task", default="sts")
    ap.add_argument("--ref", default="V3")
    ap.add_argument("--vs", nargs="+", default=["A", "P"])
    ap.add_argument("--tex")
    a = ap.parse_args()
    R = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))             # (model, length) -> head -> rate -> split -> (dev, test)
    for r in (json.loads(x) for f in a.files for x in open(f)):
        m = re.fullmatch(rf"{a.task}(?:s\d+)?(?::lr(.+))?", r["task"])
        if m and "test" in r:
            R[r["model"], r["steps"]][r["head"]][float(m[1] or 2e-5)][r["run"]] = (100 * r["dev"], 100 * r["test"])
    name = lambda h: NAMES.get(h, h)                                                                         # noqa: E731
    for m in MODELS:
        steps = sorted(n for q, n in R if q == m)
        if not steps:
            continue
        best = {}
        for n in steps:
            for h, by_rate in R[m, n].items():
                full = max(map(len, by_rate.values()))                          # a rate whose runs are not finished cannot be chosen
                best[n, h] = max((x for x, runs in by_rate.items() if len(runs) == full), key=lambda x: np.mean([d for d, _ in by_rate[x].values()]))
        runs = lambda n, h: R[m, n][h][best[n, h]]                                                           # noqa: E731, B023
        print(f"\n**{MODELS[m]}, {a.task.upper()}**: dev / test at the learning rate with the best dev score\n\n| head | " + " | ".join(f"{n:,} steps" for n in steps)
              + " |\n|---|" + "---|" * len(steps))
        for h in [*a.vs, a.ref]:
            row = []
            for n in steps:
                v = list(runs(n, h).values()) if (n, h) in best else []
                row.append(f"{np.mean(v, 0)[0]:.2f} / {np.mean(v, 0)[1]:.2f} ({best[n, h]:.0e}{f', {len(v)} runs' if len(v) != 5 else ''})".replace("e-0", "e-") if v else "-")
            print(f"| {name(h)} | " + " | ".join(row) + " |")
        if a.tex:
            with open(a.tex, "w") as f:
                f.write(figure({h: {n: np.mean([t for _, t in runs(n, h).values()]) for n in steps if (n, h) in best} for h in [*a.vs, a.ref]}, a.ref))
            a.tex = None                                                        # the first model only

        def compare(title, pairs):
            rows = []
            for n, p, q in pairs:
                d = [p[i][1] - q[i][1] for i in sorted(p.keys() & q.keys())]
                if len(d) > 1:
                    rows.append((n, d, corrected_t(d, 0)))
            if rows:
                print(f"\n| {title} | mean | 95% interval | wins | p | Holm p |\n|---|---|---|---|---|---|")
                for (n, d, (mean, lo, hi, p)), q in zip(rows, holm([x[2][3] for x in rows])):
                    print(f"| {n:,} steps | {mean:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in d)}/{len(d)} | {fmt_p(p)} | {fmt_p(q)} |")
        first = steps[0]
        for h in a.vs:
            both = [n for n in steps if (n, h) in best and (n, a.ref) in best]
            compare(f"{name(a.ref)} − {name(h)}, same length", [(n, runs(n, a.ref), runs(n, h)) for n in both])
            if (first, a.ref) in best:
                compare(f"{name(a.ref)} after {first:,} steps − {name(h)} after", [(n, runs(first, a.ref), runs(n, h)) for n in steps if (n, h) in best])


if __name__ == "__main__":
    main()
