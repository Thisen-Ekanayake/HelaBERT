#!/usr/bin/env python3
"""Writes runs of lab.py --test in the folder format of eval/run_sinhala_glue.py, so that bootstrap.py, final_tables.py and claims.py read them like harness runs.

    python lab_outputs.py v3/seeds_*.jsonl --out outputs/S        ->  outputs/S/head_<head>/<model>/<task>/results.json and run<i>/test_predictions.json
    python lab_outputs.py v3/seeds_*.jsonl --out outputs/S2 --skip-failed helabert_base        the same without the failed runs of these encoders (ablation_plan.md 8.26)
    python lab_outputs.py v3/seeds_*.jsonl --out outputs/S3 --skip-failed helabert_base --skip-collapsed        ... and without their STS runs that collapsed later (last dev score below 0.2)
    python lab_outputs.py v3/set8_*.jsonl --out outputs/S8 --settings :b8:lr1e-05        only the runs with batches of 8 at 1e-5 (tasks sts:b8:lr1e-05 and so on; 8.45, 8.46)

Only runs on the Sinhala-GLUE tasks at the benchmark's learning rate and batch size (or, with --settings, at those) with test outputs are taken. Names as in the harness: a head X@50 becomes X_hlr1e-3, runs on N training
rows with a fixed number of steps (task sts:250s500) get the ending _n250. The outputs in the records have five decimals, so a test
Spearman is computed again from them; it has to agree with the recorded one to 1e-4. Written again from scratch each time. Without lab.py --retry the lab has no restart
rule: the runs that the rule of the harness (best dev score below 0.4 on STS, below the best single-class score + 0.01 elsewhere) would have redone are counted.
With --retry a run has several attempts in the file: the last one is taken, with --first-attempts the first one. The field "broken" says whether the rule of --retry calls the run taken
here broken (best dev score below that bar, or on STS a last dev score below 0.2).
A constant prediction has Spearman 0 here, as in lab.py. In a failed run on STS the outputs may differ by less than their five decimals: there the recomputed score counts."""
import argparse
import json
import os
import re
import shutil
import sys
import warnings
from collections import defaultdict

from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../eval"), os.path.join(HERE, "repo/eval")]
import run_sinhala_glue as G  # noqa: E402

warnings.filterwarnings("ignore", message="F-score is ill-defined")
LOADERS = {"sa": G.data_sa, "old": G.data_old, "nhp": G.data_nhp, "sts": G.data_sts}


def bar(task, train, run):
    """The restart bar of the harness for a dev split."""
    if task == "sts":
        return 0.4
    y = train_test_split(train, test_size=0.2, random_state=777 * run)[1]["labels"].tolist()
    return max(float(G.macro_f1(y, [c] * len(y))) for c in set(y)) + 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-failed", nargs="*", default=[], help="encoders whose failed runs are left out")
    ap.add_argument("--skip-collapsed", action="store_true", help="with --skip-failed: also the runs on STS whose last dev score is below 0.2")
    ap.add_argument("--first-attempts", action="store_true", help="runs of lab.py --retry: the first attempt of every run instead of the last")
    ap.add_argument("--settings", default="", help="runs with another batch size or learning rate, named by the ending of their task, for example :b8:lr1e-05")
    a = ap.parse_args()
    if os.path.isdir(a.out) and os.path.basename(os.path.normpath(a.out)).startswith("S"):
        shutil.rmtree(a.out)                                                      # only ever this script's own output
    cells, gold, bars = defaultdict(dict), {}, defaultdict(dict)
    for r in (json.loads(x) for f in a.files for x in open(f)):
        few = re.fullmatch(r"(\w+)(?::(\d+)s\d+)?" + re.escape(a.settings), r["task"])
        if few and few[1] in LOADERS and "test_out" in r and not (a.first_attempts and r.get("attempt")):
            head = r["head"].replace("@50", "_hlr1e-3") + (f"_n{few[2]}" if few[2] else "")
            old = cells[r["model"], few[1], head].setdefault(r["run"], r)
            if old.get("attempt", 0) != r.get("attempt", 0):
                cells[r["model"], few[1], head][r["run"]] = max(old, r, key=lambda x: x.get("attempt", 0))
            elif old["test_out"] != r["test_out"]:
                raise SystemExit(f"two different records of {r['model']} {r['task']} {head} run {r['run']}")
    for (model, task, head), runs in sorted(cells.items()):
        kind, labels, classes, _, metric = G.TASK_CFG[task]
        labels = labels or list(range(classes))                                   # NHP: the labels are the class numbers
        if task not in gold:
            train, _, gold[task] = LOADERS[task]()
            gold[task] = list(gold[task])
            for i in {i for (_, t, _), x in cells.items() if t == task for i in x}:
                bars[task][i] = bar(task, train, i)
        folder, out = os.path.join(a.out, f"head_{head}", model, task), []
        for i, r in sorted(runs.items()):
            pred = [z[0] if kind == "reg" else labels[max(range(len(z)), key=z.__getitem__)] for z in r["test_out"]]
            failed = not r["dev"] >= bars[task][i]                                 # nan counts as failed
            if model in a.skip_failed and (failed or a.skip_collapsed and task == "sts" and not r["last"] >= 0.2):
                print(f"left out: {model} {task} {head} run {i}, best dev {100 * r['dev']:.1f}, last {100 * r['last']:.1f}, test {100 * r['test']:.1f}")
                continue
            test = float((G.spearman_corr if kind == "reg" else G.macro_f1)(gold[task], pred)) if len(set(pred)) > 1 or kind != "reg" else 0.0
            if abs(test - r["test"]) > (0.1 if failed and kind == "reg" else 1e-4):
                raise SystemExit(f"{model} {task} {head} run {i}: {test} from the outputs, {r['test']} in the record")
            os.makedirs(os.path.join(folder, f"run{i}"), exist_ok=True)
            with open(os.path.join(folder, f"run{i}/test_predictions.json"), "w") as f:
                json.dump({"pred": pred}, f)
            out.append({"run": i, "split_seed": 777 * i, "seed": r["seed"], "attempt": r.get("attempt", 0), "dir": f"run{i}", "test": {metric: test},
                        "best_dev": {"step": r["step"], metric: r["dev"]}, "broken": failed or task == "sts" and not r["last"] >= 0.2, "minutes": r["min"], "n_head_params": r["head_params"]})
        if not out:
            continue
        with open(os.path.join(folder, "results.json"), "w") as f:
            json.dump({"task": task, "model": model, "metric": metric, "runs": out}, f, indent=1)
        low = [x["run"] for x in out if not x["best_dev"][metric] >= bars[task][x["run"]]]
        again = [x["run"] for x in out if x["attempt"]]
        print(f"{model} {task} {head}: {len(out)} runs, test {100 * sum(x['test'][metric] for x in out) / max(len(out), 1):.2f}, failed runs {low or 'none'}" + (f", repeated runs {again}" if again else ""))


if __name__ == "__main__":
    main()
