#!/usr/bin/env python3
"""Summarise dual pooling results as Markdown.

    python summarize.py outputs/T1 outputs/T2 [--ref F --vs A J B D ...]

Reads every <tier>/<head dir>/<model>/<task>/results.json under the given folders. If a task of a head is in two folders, one must
be the other with runs added (the runs they share must have the same test scores), and the longer one counts. For each model and task it prints:
  - each head: test metric mean +/- std (ddof = 0, as the harness reports) over its runs, the number of runs, the
    restarts (restart rule: failed attempts that were redone, runs still failed, unused attempts), best dev,
    minutes per run (and the seconds of them that solving the head took), and diagnostics means (alpha entropy, |W_q c| / |w|, prediction agreement);
  - paired differences ref - other over the split runs both heads have (matched by run index, i.e. dev split):
    mean, 95% t-interval, and how many runs ref wins.
Scores are in percent (x 100).
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def read(folders, first=0):
    """(model, task) -> head_dir -> (results, task_dir); first: only the runs 0 .. first-1 of every head."""
    res = defaultdict(dict)
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*", "*", "*", "results.json"))):
            head_dir, model, task = path.split(os.sep)[-4:-1]
            with open(path) as f:
                new = json.load(f), os.path.dirname(path)
            old = res[(model, task)].get(head_dir)
            if old:
                a, b = ({x["run"]: x["test"] for x in r["runs"]} for r, _ in (old, new))
                if any(a[i] != b[i] for i in a.keys() & b.keys()) or not (a.keys() <= b.keys() or b.keys() <= a.keys()):
                    raise SystemExit(f"{old[1]} and {new[1]} hold different runs")
            if not old or len(new[0]["runs"]) > len(old[0]["runs"]):
                res[(model, task)][head_dir] = new
    if first:
        for heads in res.values():
            for r, _ in heads.values():
                r["runs"] = [x for x in r["runs"] if x["run"] < first]
    return res


def load(folders):
    return {k: {h: r for h, (r, _) in heads.items()} for k, heads in read(folders).items()}


def runs_by_index(r):
    return {x["run"]: 100 * x["test"][r["metric"]] for x in r["runs"]}


def diag_mean(r, key):
    vals = [x["diagnostics"][key] for x in r["runs"] if key in x.get("diagnostics", {})]
    return sum(vals) / len(vals) if vals else None


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ref", default="head_F")
    ap.add_argument("--vs", nargs="*", default=None, help="head dirs to compare with --ref (default: all others)")
    a = ap.parse_args()
    res = load(a.folders)
    for (model, task) in sorted(res):
        heads = res[(model, task)]
        metric = next(iter(heads.values()))["metric"]
        print(f"\n### {model} / {task} ({metric}, x100)\n")
        print("| head | test mean ± std | runs | restarts | best dev | min/run | solve s | α entropy | |W_q c|/|w| | agree |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for h in sorted(heads):
            r = heads[h]
            v = list(runs_by_index(r).values())
            mean = sum(v) / len(v)
            std = math.sqrt(sum((x - mean) ** 2 for x in v) / len(v))
            dev = sum(100 * x["best_dev"][metric] for x in r["runs"]) / len(r["runs"])
            mins = sum(x["minutes"] for x in r["runs"]) / len(r["runs"])
            solve = [x["start"]["seconds"] for x in r["runs"] if "seconds" in x.get("start", {})]
            agree = diag_mean(r, "pred_agree")
            if agree is None and diag_mean(r, "pred_max_abs_diff") is not None:
                agree = 1.0 - min(1.0, diag_mean(r, "pred_max_abs_diff"))
            flag = "" if r.get("complete") else " (incomplete)"
            # restart rule: failed attempts that were redone, runs still below the bar after the last restart, and
            # attempts recorded under another bar that this bar does not use
            restarts = "-"
            if r.get("restart_rule"):
                restarts = str(sum(len(x.get("failed_attempts", [])) for x in r["runs"]))
                still = sum(bool(x.get("failed")) for x in r["runs"])
                unused = sum(len(x.get("unused_attempts", [])) for x in r["runs"])
                restarts += (f" ({still} failed)" if still else "") + (f" ({unused} unused)" if unused else "")
            print(f"| {h}{flag} | {mean:.2f} ± {std:.2f} | {len(v)} | {restarts} | {dev:.2f} | {mins:.1f} | {f'{sum(solve) / len(solve):.0f}' if solve else '-'} | "
                  f"{fmt(diag_mean(r, 'alpha_entropy_mean'), 3)} | {fmt(diag_mean(r, 'query_ratio_mean'), 3)} | "
                  f"{fmt(agree, 3)} |")
        if a.ref not in heads:
            continue
        others = [h for h in sorted(heads) if h != a.ref and (a.vs is None or h in a.vs)]
        rows = []
        ref = runs_by_index(heads[a.ref])
        for h in others:
            oth = runs_by_index(heads[h])
            common = sorted(set(ref) & set(oth))
            if not common:
                continue
            d = [ref[i] - oth[i] for i in common]
            m = sum(d) / len(d)
            if len(d) > 1:
                sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
                half = T975.get(len(d) - 1, 1.96) * sd / math.sqrt(len(d))
                ci = f"[{m - half:+.2f}, {m + half:+.2f}]"
            else:
                ci = "-"
            rows.append(f"| {a.ref} − {h} | {m:+.2f} | {ci} | {sum(x > 0 for x in d)}/{len(d)} |")
        if rows:
            print(f"\n| paired difference | mean | 95% CI | {a.ref} wins |\n|---|---|---|---|")
            print("\n".join(rows))


if __name__ == "__main__":
    main()
