"""Independent check of the main comparison of dual pooling v3 (dual_pooling_v3.md, 6.1): the scores again from the saved raw test predictions and
the benchmark's own test files, with sklearn and scipy, and the paired tests written anew. Uses neither the harness nor the report scripts.
    python recheck_main.py [RESULTS] [DATA]        on the lab server, in its main folder (default: outputs/M, repo/data/sinhala-glue)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "outputs/M"
DATA = sys.argv[2] if len(sys.argv) > 2 else "repo/data/sinhala-glue"
MODELS = ("helabert_small_new", "helabert_base")
TASKS = {"sa": ("sinhala-sentiment-analysis/test.tsv", None, "comment_sentiment"),         # file, columns that must not be empty (None: all), label
         "old": ("SOLD/SOLD_test.tsv", ["text", "label"], "label"),
         "nhp": ("sinhala-headline-prediction/test.tsv", None, "is_headline"),
         "sts": ("semantic-textual-similarity/test.tsv", None, "similarity")}


def score(task, gold, pred):
    return stats.spearmanr(gold, pred)[0] if task == "sts" else f1_score(gold, pred, average="macro")


scores, worst = {}, 0.0
for task, (path, needed, label) in TASKS.items():
    gold = pd.read_csv(os.path.join(DATA, path), sep="\t").dropna(subset=needed)[label].tolist()
    print(f"{task}: {len(gold)} test rows")
    for model in MODELS:
        for head in "A", "P", "V3":
            folder = os.path.join(RESULTS, f"head_{head}", model, task)
            with open(os.path.join(folder, "results.json")) as f:
                runs = json.load(f)["runs"]
            values = []
            for run in runs:
                with open(os.path.join(folder, run.get("dir", f"run{run['run']}"), "test_predictions.json")) as f:
                    pred = json.load(f)["pred"]
                assert len(pred) == len(gold)
                values.append(score(task, gold, pred))
                worst = max(worst, abs(values[-1] - run["test"]["spearman_corr" if task == "sts" else "macro_f1"]))
            scores[model, task, head] = 100 * np.array(values)
print(f"largest difference between these scores and the recorded ones: {worst:.1e}\n")

for model in MODELS:
    for task in TASKS:
        a, p, v = (scores[model, task, h] for h in ("A", "P", "V3"))
        print(f"{model:19s} {task:4s} standard {a.mean():.2f}  default {p.mean():.2f}  v3 {v.mean():.2f}  runs {len(a)}, {len(p)}, {len(v)}")
print()
for head, name in ("A", "standard"), ("P", "default"):
    for title, tasks in ("all tasks", list(TASKS)), ("without STS", [t for t in TASKS if t != "sts"]):
        cells = [scores[m, t, "V3"] - scores[m, t, head] for m in MODELS for t in tasks]
        d = np.mean(cells, axis=0)                                          # one difference per run index
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        print(f"v3 - {name}, {title} ({len(cells)} cells): {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}], paired t p {stats.ttest_1samp(d, 0)[1]:.1e}, "
              f"Wilcoxon p {stats.wilcoxon(d)[1]:.4f}, ahead in {(d > 0).sum()} of {len(d)} runs and {sum(c.mean() > 0 for c in cells)} of {len(cells)} cells")
