#!/usr/bin/env python3
"""Checks every stored run of the dual pooling experiments against its own raw data. Shares no code with the harness, the lab trainer or the report scripts: the test
labels come from the benchmark's files with pandas, the scores from sklearn and scipy.

    python recheck_all.py [RESULTS] [DATA]          (default: results/dual_pooling and data/sinhala-glue of this repository; CPU, about half a minute; stops if RESULTS holds no runs)

Harness runs (RESULTS/outputs/<tier>/<head>/<model>/<task>/):
  - the test score again from the saved predictions of every run; mean, std and max of the file
  - the best dev score and its step again from the progress file of the run (first best evaluation, as the harness keeps its checkpoint); no evaluation without a score before it
  - settings: the benchmark's for every head, the head and its learning rate as in the folder name; split seed 777 x run, seed 777 + attempt, runs 0 .. n-1 once each
  - restart rule: replaced attempts really below the bar, kept runs above it (or marked failed), the same bar for all heads of a task
  - the same steps of evaluation for all heads of an encoder and task
Lab runs (RESULTS/v3/lab/*.jsonl):
  - the test score again from the saved outputs (five decimals), for the paper's tasks from the saved labels and predictions
  - best and last dev score again from the curve; the same number of steps for all heads; the same test labels for all heads of a split; a run in two files must be the same run
  - runs of lab.py --dev-out: an output for every held-out row; the best dev score again from them where one checkpoint made them all
  - runs of lab.py --retry (field attempt): seed 1000 + run + 10,000 x attempt (edge_hs_*: 777 + 10,000 x attempt, the benchmark's start for every split); every replaced attempt really broken, every kept one not (or the fourth); the same runs for all heads of a file
Everything that is not as it should be is listed, the exit code is then 1."""
import csv
import glob
import json
import os
import re
import sys
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/dual_pooling")
DATA = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data/sinhala-glue")
FILES = {"sa": ("sinhala-sentiment-analysis/{}.tsv", None, "comment_sentiment"), "old": ("SOLD/SOLD_{}.tsv", ["text", "label"], "label"),
         "nhp": ("sinhala-headline-prediction/{}.tsv", None, "is_headline"), "sts": ("semantic-textual-similarity/{}.tsv", None, "similarity")}
LABELS = {"sa": ["NEUTRAL", "POSITIVE", "NEGATIVE"], "old": ["NOT", "OFF"], "nhp": [0, 1]}         # class numbers of the lab's outputs
BENCH = {"lr": 2e-5, "batch": 32, "epochs": 5, "warmup_ratio": 0.06, "weight_decay": 1e-8, "max_len": 512, "fp16": True, "max_train": 0}
problems, count = [], Counter()


def bad(*what):
    problems.append(" ".join(map(str, what)))


def labels(task, part):
    path, needed, col = FILES[task]
    return pd.read_csv(os.path.join(DATA, path.format(part)), sep="\t").dropna(subset=needed)[col].tolist()


GOLD, TRAIN = {t: labels(t, "test") for t in FILES}, {t: labels(t, "train") for t in FILES}


def score(task, pred):
    if task == "sts":
        return stats.spearmanr(GOLD[task], pred)[0] if len(set(pred)) > 1 else float("nan")
    return f1_score(GOLD[task], pred, average="macro")


def bar(task, run, spec):
    """The bar of the restart rule: a number, or const+M: the best macro F1 of a single class on this dev split, plus M."""
    if not str(spec).startswith("const+"):
        return float(spec)
    y = train_test_split(TRAIN[task], test_size=0.2, random_state=777 * run)[1]
    return max(f1_score(y, [c] * len(y), average="macro") for c in set(y)) + float(spec[6:])


def progress(path, task):
    """(steps, scores) of the dev evaluations of a harness run"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    key = "spearman_corr" if task == "sts" else "macro_f1"
    return [int(float(r["global_step"])) for r in rows], np.array([float(r[key] or "nan") for r in rows])


def harness():
    steps, bars, kinds = defaultdict(set), defaultdict(set), Counter()
    for path in sorted(glob.glob(os.path.join(RESULTS, "outputs/*/*/*/*/results.json"))):
        tier, head, model, task = path.split(os.sep)[-5:-1]
        where = f"{tier}/{head}/{model}/{task}"
        with open(path) as f:
            r = json.load(f)
        kinds[tier] += len(r["runs"])
        if "smoke" in head or task not in FILES:
            count["smoke test files, not checked"] += 1
            continue
        s, runs, key = r["settings"], r["runs"], r["metric"]
        few = re.search(r"_n(\d+)$", head)
        want = {**BENCH, **({"epochs": s["epochs"]} if few else {})}
        for k, v in want.items():
            if s.get(k) != v:
                bad(where, "setting", k, s.get(k), "instead of", v)
        name = re.fullmatch(r"head_(\w+?)(?:_hlr([\de.-]+))?(?:_n\d+)?", head)
        if s["head"] != name[1] or (s["head_lr"] or 0) != float(name[2] or 0):
            bad(where, "folder name and settings differ:", s["head"], s["head_lr"])
        if os.path.basename(r["model"]) != model or r["task"] != task:
            bad(where, "wrong model or task", r["model"], r["task"])
        if not r["complete"] or [x["run"] for x in runs] != list(range(s["n_runs"])):
            bad(where, "incomplete:", [x["run"] for x in runs], "of", s["n_runs"])
        v = np.array([x["test"][key] for x in runs])
        if max(abs(v.mean() - r["mean"]), abs(v.std() - r["std"]), abs(v.max() - r["max"])) > 1e-9:
            bad(where, "mean, std or max of the file is not that of its runs")
        rule = r.get("restart_rule") or {}
        if rule:
            bars[task].add(str(rule["below"]))
        for x in runs:
            folder = os.path.join(os.path.dirname(path), x.get("dir", f"run{x['run']}"))                  # files from before the restart rule have no dir and attempt
            count["harness runs"] += 1
            if x["split_seed"] != 777 * x["run"] or x.get("seed", 777) != 777 + x.get("attempt", 0):
                bad(where, "run", x["run"], "seeds", x["split_seed"], x.get("seed"))
            saved = os.path.join(folder, "test_predictions.json")
            if not os.path.exists(saved):
                bad(where, "run", x["run"], "has no saved predictions")
                continue
            with open(saved) as f:
                pred = json.load(f)["pred"]
            if len(pred) != len(GOLD[task]):
                bad(where, "run", x["run"], len(pred), "predictions for", len(GOLD[task]), "test rows")
                continue
            again = score(task, pred)
            count["largest difference, test, x 1e-9"] = max(count["largest difference, test, x 1e-9"], abs(again - x["test"][key]) * 1e9)
            if not abs(again - x["test"][key]) < 1e-9:
                bad(where, "run", x["run"], "test", x["test"][key], "but from the predictions", again)
            st, dev = progress(os.path.join(folder, "training_progress_scores.csv"), task)
            k = int(np.nanargmax(dev))
            if np.isnan(dev[0]):
                bad(where, "run", x["run"], "has no score at its first evaluation: the harness would keep that checkpoint")
            if x["best_dev"]["step"] != st[k] or abs(x["best_dev"][key] - dev[k]) > 1e-9:
                bad(where, "run", x["run"], "best dev", x["best_dev"], "but the progress file says", st[k], dev[k])
            if not few:
                steps[model, task].add(tuple(st))
            if rule:
                b = bar(task, x["run"], rule["below"])
                if (x["best_dev"][key] < b) != bool(x.get("failed")):
                    bad(where, "run", x["run"], "best dev", x["best_dev"][key], "bar", b, "marked failed:", x.get("failed"))
                count["runs still below the bar after all restarts"] += bool(x.get("failed"))
                for y in x.get("failed_attempts", []):
                    count["replaced attempts"] += 1
                    if not y["best_dev"][key] < b:
                        bad(where, "run", x["run"], "replaced an attempt that had reached the bar", y["best_dev"], b)
    for k, v in steps.items():
        if len(v) != 1:
            bad(*k, "heads were evaluated at different steps", [len(x) for x in v])
    for k, v in bars.items():
        if len(v) != 1:
            print(f"note: {k} has restart bars {sorted(v)}")
    print("harness runs per tier:", dict(kinds))


def lab():
    seen, steps, gold, worst, collapsed, tries, older = {}, defaultdict(set), {}, 0.0, Counter(), defaultdict(dict), {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "v3/lab/*.jsonl"))):
        file = os.path.basename(path)
        for n, r in enumerate(map(json.loads, open(path)), 1):
            where, task = f"{file}:{n} {r['model']} {r['task']} {r['head']} run {r['run']} seed {r['seed']}", re.split(r"[:s]\d|:", r["task"])[0]
            count["lab records"] += 1
            curve = r.get("curve") or []
            paper = ":paper" in r["task"]
            if curve:
                last, tuned = curve[-1][1], [c for c in curve if c[0] > 0]
                if abs(last - r["last"]) > 2e-5:
                    bad(where, "last", r["last"], "but the curve ends at", last)
                if not paper and tuned and "+r" not in r["head"]:
                    top = max(c[1] for c in curve)                            # a solved head may be best before the first step
                    if min(abs(top - r["dev"]), abs(max(c[1] for c in tuned) - r["dev"])) > 2e-5:
                        bad(where, "best dev", r["dev"], "but the curve says", top)
                    at = [c[1] for c in curve if c[0] == r["step"]]
                    if at and abs(at[0] - r["dev"]) > 2e-5:
                        bad(where, "dev", r["dev"], "is not the score at its step", r["step"], at)
            if "test_out" in r and task in FILES:
                z = np.array(r["test_out"], float)
                if len(z) != len(GOLD[task]):
                    bad(where, len(z), "outputs for", len(GOLD[task]), "test rows")
                    continue
                pred = z[:, 0].tolist() if task == "sts" else [LABELS[task][k] for k in z.argmax(1)]
                again, count["lab runs with test outputs"] = score(task, pred), count["lab runs with test outputs"] + 1
                again = 0.0 if np.isnan(again) else again
                flat = task == "sts" and z.std() < 1e-3                       # outputs that differ by less than their rounding
                count["... of them (nearly) constant on STS"] += flat
                if not flat:
                    worst = max(worst, abs(again - r["test"]))
                    if abs(again - r["test"]) > 2e-4:
                        bad(where, "test", r["test"], "but from the outputs", again)
            if "dev_out" in r:
                y = train_test_split(TRAIN[task], test_size=0.2, random_state=777 * r["run"])[1]
                z = np.array(r["dev_out"], float)
                count["lab runs with outputs for the held-out rows"] += 1
                if len(z) != len(y) or not np.isfinite(z).all() or not set(r["dev_out_steps"]) <= {c[0] for c in curve}:
                    bad(where, len(z), "outputs for", len(y), "held-out rows, checkpoints", r["dev_out_steps"])
                elif set(r["dev_out_steps"]) == {r["step"]}:                  # one checkpoint for both halves and for the run: then it is the best dev score
                    count["... of them with one checkpoint, dev score checked"] += 1
                    again = stats.spearmanr(y, z[:, 0])[0] if task == "sts" else f1_score(y, [LABELS[task][k] for k in z.argmax(1)], average="macro")
                    if abs(again - r["dev"]) > 2e-4 and not (task == "sts" and z.std() < 1e-3):
                        bad(where, "dev", r["dev"], "but from the outputs for the held-out rows", again)
            if paper:
                count["lab runs of the paper's tasks"] += 1
                again = f1_score(r["gold"], r["pred"], average="macro")
                worst = max(worst, abs(again - r["last"]))
                if abs(again - r["last"]) > 1e-4 or len(r["gold"]) != r["n_test"]:
                    bad(where, "test", r["last"], "but from the predictions", again, "rows", len(r["gold"]), r["n_test"])
                if gold.setdefault((task, r["task"].endswith("dry"), r["run"], r["seed"]), r["gold"]) != r["gold"]:          # dry: a practice split of the training rows
                    bad(where, "has other test labels than the other heads of this split")
                collapsed[r["head"]] += len(set(r["pred"])) == 1
            key = (r["model"], r["task"], r["head"], r["run"], r["seed"])
            if key in seen and (seen[key][1].get("test_out"), seen[key][1].get("pred"), seen[key][1]["dev"]) != (r.get("test_out"), r.get("pred"), r["dev"]):
                count["runs in two files with different results (another machine or option)"] += 1
                if file.startswith("seeds") and seen[key][0].startswith("seeds") or paper and "smoke" not in file + seen[key][0]:
                    bad(where, "differs from the same run in", seen[key][0], ":", r["dev"], seen[key][1]["dev"])
            elif key in seen:
                count["runs that are in two files, identical"] += 1
            seen.setdefault(key, (file, r))
            if "steps" in r and (file.startswith(("seeds", "paper", "enc_")) or "attempt" in r):
                steps[r["model"], r["task"]].add(r["steps"])
            if (file.startswith(("seeds", "enc_")) or "attempt" in r) and r["seed"] != (777 if file.startswith("edge_hs") else 1000 + r["run"]) + 10000 * r.get("attempt", 0):
                bad(where, "has another seed than planned")
            if "attempt" in r:
                tries[file, r["model"], r["task"], r["head"]].setdefault(r["run"], {})[r["attempt"]] = r
            elif file.startswith("seeds"):
                older[r["model"], r["task"], r["head"], r["run"]] = r
    kept = defaultdict(dict)

    def is_broken(r, task):
        task = task.split(":")[0]
        return not (r["dev"] >= bar(task, r["run"], 0.4 if task == "sts" else "const+0.01") and (task != "sts" or r["last"] >= 0.2))
    for (file, model, task, head), runs in tries.items():
        kept[file, model, task][head] = set(runs)
        for i, t in runs.items():
            if 0 not in t and (model, task, head, i) in older:                    # lab.py --known: the first attempt is in an older file
                t[0], count["repeats of runs from an older file"] = older[model, task, head, i], count["repeats of runs from an older file"] + 1
            broken = [is_broken(t[k], task) for k in sorted(t)]
            count["runs with the repeat rule"] += 1
            count["... of them repeated"] += len(t) > 1
            count["... of them broken in the last attempt too"] += broken[-1]
            most = 10 if file.startswith(("set8", "base40", "enc_ixl_main", "enc_mc4_main", "enc_xlm_main")) else 4        # at most three repeats, in later main comparisons nine (8.46, 8.47)
            if sorted(t) != list(range(len(t))) or not all(broken[:-1]) or broken[-1] and len(t) != most:
                bad(file, model, task, head, "run", i, "attempts", sorted(t), "broken:", broken)
    for k, v in kept.items():
        for h, x in v.items():                                                    # a run that is missing here has to be in an older file, and fine
            lost = [i for i in sorted(set.union(*v.values()) - x) if (*k[1:], h, i) not in older or is_broken(older[(*k[1:], h, i)], k[2])]
            if lost:
                bad(*k, h, "lacks the runs", lost)
    for k, v in steps.items():
        if len(v) != 1:
            bad(*k, "heads were trained for different numbers of steps", v)
    print(f"largest difference between a lab test score and the one from its saved outputs: {worst:.1e}")
    print("runs of the paper's tasks that end with one class for every text:", {k: v for k, v in collapsed.items() if v})


if __name__ == "__main__":
    print("test rows:", {t: len(v) for t, v in GOLD.items()}, "| train rows:", {t: len(v) for t, v in TRAIN.items()})
    harness()
    lab()
    if not count["harness runs"] or not count["lab records"]:                     # a wrong folder must not pass as "0 problems"
        sys.exit(f"nothing checked: {RESULTS} holds {count['harness runs']} harness runs and {count['lab records']} lab records; RESULTS is the folder with outputs/ and v3/lab/")
    for k, v in count.items():
        print(f"{k}: {v if isinstance(v, int) else f'{v:.3g}'}")
    print(f"\n{len(problems)} problems")
    for p in problems:
        print(" -", p)
    sys.exit(bool(problems))
