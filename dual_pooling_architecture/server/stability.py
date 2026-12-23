#!/usr/bin/env python3
"""How steady is fine-tuning with each head? From the dev score at every evaluation of the official runs (training_progress_scores.csv).

    python stability.py outputs/M outputs/V3 outputs/T1 outputs/T2 [--heads head_A head_P head_F head_V3] [--models ...] [--drop 5] [--list] [--lab v3/*.jsonl]

A run has a *drop* if its dev score (x100) falls at least --drop points below its best so far at some later evaluation, and it is *lost* if it is still that far below
at the last evaluation. (The checkpoint with the best dev score is tested, so a lost run costs what it would still have gained.) --list shows these runs.

A second table counts runs on STS that *collapsed*: the last dev score is below 20, because the encoder gives (nearly) the same [CLS] state for every text. The harness repeats a
run that never got above 40 with another seed; here every first attempt counts. --lab adds the runs of lab.py (no repeats there), which have their own columns."""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

from final_tables import MODELS, NAMES, TASKS


def curves(folders):
    """{(model, task, head): {run: [dev scores x100]}}; a run found in two folders counts once (the first folder wins)."""
    out = defaultdict(dict)
    for folder in folders:
        for path in glob.glob(os.path.join(folder, "*", "*", "*", "run*", "training_progress_scores.csv")):
            head, model, task, run = path.split(os.sep)[-5:-1]
            if not run[3:].isdigit() or int(run[3:]) in out[model, task, head]:
                continue
            with open(path) as f:
                rows = list(csv.DictReader(f))
            name = "spearman_corr" if task == "sts" else "macro_f1"
            out[model, task, head][int(run[3:])] = [100 * float(r[name] or 0) for r in rows]        # empty: a constant prediction, no correlation
    return out


def collapses(C, lab, models):
    """STS runs that end without any correlation: first attempts in the harness, and runs of lab.py (benchmark settings: 2e-5, five epochs, all rows, head's own rate)."""
    L = defaultdict(dict)
    for path in lab:
        for r in map(json.loads, open(path)):
            if r["task"] == "sts" and len(r.get("curve", [])) > 5 and "@" not in r["head"] and "+r" not in r["head"] and not r.get("paper"):
                L[r["model"], r["head"]][os.path.basename(path), r["run"], r["seed"]] = 100 * r["last"]
    print("\nRuns on STS that collapsed (last dev score below 20) / runs\n\n| encoder | head | harness, first attempts | lab |\n|---|---|---|---|")
    for m in models:
        for h in sorted({k[2] for k in C if k[0] == m and k[1] == "sts"} | {"head_" + k[1] for k in L if k[0] == m}):
            if "smoke" in h:
                continue
            v, w = [x[-1] for x in C.get((m, "sts", h), {}).values()], list(L.get((m, h[5:]), {}).values())
            count = lambda x: f"{sum(abs(y) < 20 for y in x)} / {len(x)}" if x else "-"  # noqa: E731
            print(f"| {MODELS.get(m, m)} | {NAMES.get(h, h)} | {count(v)} | {count(w)} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--heads", nargs="*", default=["head_A", "head_P", "head_F", "head_V3"])
    ap.add_argument("--models", nargs="*", default=["helabert_small_new", "helabert_base"])
    ap.add_argument("--drop", type=float, default=5)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--lab", nargs="*", default=[], help="result files of lab.py for the table of collapsed runs")
    a = ap.parse_args()
    C, seen = curves(a.folders), []
    print(f"Runs with a drop of {a.drop:g} points or more in dev score (lost at the end) / runs\n")
    print("| encoder | task | " + " | ".join(NAMES.get(h, h) for h in a.heads) + " |\n|" + "---|" * (2 + len(a.heads)))
    for m in a.models:
        for t in TASKS:
            line = []
            for h in a.heads:
                drops = lost = 0
                for i, v in sorted(C.get((m, t, h), {}).items()):
                    top, worst, at = v[0], 0.0, 0
                    for k, x in enumerate(v):
                        if top - x > worst:
                            worst, at = top - x, k
                        top = max(top, x)
                    if worst >= a.drop:
                        drops += 1
                        lost += top - v[-1] >= a.drop
                        seen.append(f"{MODELS[m]} {TASKS[t]} {NAMES.get(h, h)} run {i}: largest drop {worst:.0f} at evaluation {at + 1} of {len(v)}: " + " ".join(f"{x:.0f}" for x in v))
                n = len(C.get((m, t, h), {}))
                line.append(f"{drops} ({lost}) / {n}" if n else "-")
            print(f"| {MODELS[m]} | {TASKS[t]} | " + " | ".join(line) + " |")
    collapses(C, a.lab, a.models)
    if a.list:
        print("\n" + "\n".join(seen))


if __name__ == "__main__":
    main()
