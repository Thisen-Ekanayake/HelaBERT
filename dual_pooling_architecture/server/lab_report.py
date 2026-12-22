#!/usr/bin/env python3
"""Compare heads from lab.py's JSON lines: per task the mean score, then paired differences to reference heads.

Pairs share model, task, dev split and seed. For every head: the mean difference per task, and over all tasks together
(tasks weighted equally) with a 95% t-interval over the splits/seeds, where one observation is a split's difference
averaged over the tasks. --key test compares test scores (final comparison only); the default is dev.

Usage: python lab_report.py v3/s1_*.jsonl --ref A,P [--key dev]
"""
import argparse
import collections
import json

import numpy as np
from scipy import stats

ORDER = ["sa", "nhp", "sts", "old", "category", "source", "style", "sentiment"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default="A,P")
    ap.add_argument("--key", default="dev", choices=["dev", "last", "test"])
    ap.add_argument("--heads", help="only these heads (and the references)")
    a = ap.parse_args()
    D, info = collections.defaultdict(dict), {}
    for fn in a.files:
        for line in open(fn):
            r = json.loads(line)
            if a.key in r:
                D[(r["model"], r["head"])][(r["task"], r["run"], r["seed"])] = 100 * r[a.key]
                info[(r["model"], r["head"])] = r["head_params"]
    refs = a.ref.split(",")
    for model in sorted({m for m, _ in D}):
        heads = [h for m, h in D if m == model]
        if a.heads:
            heads = [h for h in heads if h in a.heads.split(",") + refs]
        have = {k[0] for h in heads for k in D[(model, h)]}
        tasks = [t for t in ORDER if t in have] + sorted(have - set(ORDER), key=lambda t: (t.split(":")[0], "s" in t.split(":")[-1],
                                                          int(t.split(":")[1].split("s")[0]) if ":" in t else 0))
        print(f"\n## {model} ({a.key}, x100)")
        print(f"{'head':18s}" + "".join(f"{t:>15s}" for t in tasks) + "".join(f"{'all - ' + r:>24s}" for r in refs))
        for h in heads:
            row = f"{h:18s}"
            for t in tasks:
                v = [x for k, x in D[(model, h)].items() if k[0] == t]
                row += f"{np.mean(v):8.2f}±{np.std(v):4.2f}/{len(v)}" if v else f"{'-':>15s}"
            for r in refs:
                row += f"{overall(D[(model, h)], D.get((model, r), {}), tasks):>24s}" if h != r else f"{'':>24s}"
            print(row)
        for r in refs:
            print(f"\n  paired difference to {r}: mean ± standard error (wins/pairs)")
            for h in heads:
                if h == r:
                    continue
                row = f"  {h:18s}"
                for t in tasks:
                    d = [D[(model, h)][k] - v for k, v in D.get((model, r), {}).items() if k[0] == t and k in D[(model, h)]]
                    row += (f"{np.mean(d):+7.2f}±{np.std(d, ddof=1) / len(d) ** .5:4.2f} ({sum(x > 0 for x in d)}/{len(d)})"
                            if len(d) > 1 else f"{'-':>18s}")
                print(row)


def overall(x, ref, tasks):
    """Mean over tasks of the paired differences, 95% t-interval over (run, seed) that have every task."""
    keys = sorted({k[1:] for k in x} & {k[1:] for k in ref})
    d = [np.mean([x[(t,) + k] - ref[(t,) + k] for t in tasks]) for k in keys
         if all((t,) + k in x and (t,) + k in ref for t in tasks)]
    if len(d) < 2:
        return "-"
    m, h = np.mean(d), stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / len(d) ** .5
    return f"{m:+.2f} [{m - h:+.2f},{m + h:+.2f}]"


if __name__ == "__main__":
    main()
