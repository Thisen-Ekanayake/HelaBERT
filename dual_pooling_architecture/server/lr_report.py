#!/usr/bin/env python3
"""Every head at its own best learning rate (ablation_plan.md 8.13), from runs of lab.py --lr ... --test.

    python lr_report.py v3/lr_*.jsonl [--ref V3] [--vs A P V1] [--at 2e-5]

First dev / test scores (x100, mean over the dev splits) of every head at every rate; the rate with the best dev mean is the head's rate for that
task (bold). Then ref - other at these rates, paired by split: mean, 95% t-interval, wins, p, Holm over the tasks, and the mean over the tasks, with
and without STS. --at RATE: compare every head at this one rate instead (8.18)."""
import argparse
import json
from collections import defaultdict

import numpy as np

from bootstrap import fmt_p, holm
from paper_report import MODELS, NAMES, corrected_t

ORDER = {"sts": "STS", "nhp": "NHP", "sa": "SA", "old": "OLD"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default="V3")
    ap.add_argument("--vs", nargs="+", default=["A", "P"])
    ap.add_argument("--at", type=float, help="compare all heads at this rate instead of each at its best")
    a = ap.parse_args()
    R = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))             # (model, task) -> head -> rate -> split -> (dev, test)
    for r in (json.loads(x) for f in a.files for x in open(f)):
        task, _, rate = r["task"].partition(":lr")
        if task in ORDER and "test" in r:
            R[r["model"], task][r["head"]][float(rate or 2e-5)][r["run"]] = (100 * r["dev"], 100 * r["test"])
    name = lambda h: "v3" if h == "V3" else NAMES.get(h, h)                                                  # noqa: E731
    for m in MODELS:
        cells = [t for t in ORDER if (m, t) in R]
        if not cells:
            continue
        rates = sorted({x for t in cells for h in R[m, t].values() for x in h})
        print(f"\n**{MODELS[m]}**: dev / test, mean over the splits\n\n| task | head | " + " | ".join(f"{x:.0e}".replace("e-0", "e-") for x in rates)
              + " |\n|---|---|" + "---|" * len(rates))
        best = {}
        for t in cells:
            for h in [*a.vs, a.ref]:
                v = {x: np.mean(list(runs.values()), 0) for x, runs in R[m, t][h].items()}
                if not v:
                    continue
                if a.at and a.at not in v:
                    continue
                best[t, h] = a.at or max(v, key=lambda x: v[x][0])
                show = [f"{v[x][0]:.2f} / {v[x][1]:.2f}" + (f" ({len(R[m, t][h][x])})" if len(R[m, t][h][x]) != 5 else "") if x in v else "-" for x in rates]
                print(f"| {ORDER[t]} | {name(h)} | " + " | ".join(f"**{s}**" if x == best[t, h] else s for x, s in zip(rates, show)) + " |")
        for h in a.vs:
            rows = []
            for t in cells:
                if (t, h) in best and (t, a.ref) in best:
                    p, q = R[m, t][a.ref][best[t, a.ref]], R[m, t][h][best[t, h]]
                    d = {i: p[i][1] - q[i][1] for i in sorted(p.keys() & q.keys())}
                    rows.append((t, d, corrected_t(list(d.values()), 0)))
            if not rows:
                continue
            print(f"\n| {name(a.ref)} − {name(h)}, test, {f'both at {a.at:g}' if a.at else 'each at its best rate'} | mean | 95% interval | wins | p | Holm p |\n|---|---|---|---|---|---|")
            for (t, d, (mean, lo, hi, p)), q in zip(rows, holm([x[2][3] for x in rows])):
                print(f"| {ORDER[t]} ({best[t, a.ref]:g} and {best[t, h]:g}) | {mean:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in d.values())}/{len(d)} | {fmt_p(p)} | {fmt_p(q)} |")
            for title, part in ("mean", rows), ("without STS, mean", [x for x in rows if x[0] != "sts"]):
                if title != "mean" and len(part) == len(rows):
                    continue
                seeds = sorted(set.intersection(*(set(d) for _, d, _ in part))) if part else []
                if len(part) > 1 and len(seeds) > 1:
                    v = [float(np.mean([d[i] for _, d, _ in part])) for i in seeds]
                    mean, lo, hi, p = corrected_t(v, 0)
                    print(f"| **{title} of {len(part)}** | {mean:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in v)}/{len(v)} | {fmt_p(p)} | - |")


if __name__ == "__main__":
    main()
