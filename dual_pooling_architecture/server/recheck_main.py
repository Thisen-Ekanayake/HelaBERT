"""Independent check of a main comparison of dual pooling v3 (dual_pooling_v3.md, 6.1 and 6.3): the scores again from the saved raw test predictions and the benchmark's own
test files, with sklearn and scipy, and the tests written anew. Uses neither the harness nor the report scripts.

    python recheck_main.py [FOLDER ...] [--ref V3] [--vs A P] [--models ...] [--tasks ...] [--tail _n250] [--reps 4000] [--data DIR]
        in the main folder of the lab server or of the repository; default: the folder M, the primary comparison (CPU, a few seconds)

For REF minus every other head, over all tasks and without STS:
  over the runs     every run averaged over the cells (encoder x task) that all have it, paired t and Wilcoxon; two encoders that share no runs: every run averaged
                    over the tasks of its encoder, then Welch's t of one encoder's differences against the other's with the sign changed
  every run         if the cells have different runs: the mean of the cell means, variance = sum of s^2 / n over the cells, Welch-Satterthwaite degrees of freedom
  over the rows     the test rows of every task drawn again (the same for all encoders, heads and runs), scores computed on the drawn rows; 95% by percentiles, p by shifting"""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

TASKS = {"sa": ("sinhala-sentiment-analysis/test.tsv", None, "comment_sentiment"),         # file, columns that must not be empty (None: all), label
         "old": ("SOLD/SOLD_test.tsv", ["text", "label"], "label"),
         "nhp": ("sinhala-headline-prediction/test.tsv", None, "is_headline"),
         "sts": ("semantic-textual-similarity/test.tsv", None, "similarity")}


def drawn(job):
    """Scores (x100) of all runs on rows drawn with replacement: array draws x runs. f1: class numbers, else ranks"""
    f1, gold, preds, reps, seed = job
    rng, n, out = np.random.default_rng(seed), len(gold), np.empty((reps, len(preds)))
    if f1:
        k = int(max(gold.max(), preds.max())) + 1
        code = gold * k + preds + k * k * np.arange(len(preds))[:, None]                      # one number per run, true class and predicted class
    for b in range(reps):
        i = rng.integers(0, n, n)
        if f1:
            m = np.bincount(code[:, i].ravel(), minlength=len(preds) * k * k).reshape(-1, k, k)
            hit, all_ = np.einsum("rcc->rc", m), m.sum(1) + m.sum(2)
            there = all_ > 0
            out[b] = 100 * (np.where(there, 2 * hit / np.where(there, all_, 1), 0).sum(1) / there.sum(1))
        else:
            g, p = stats.rankdata(gold[i]), stats.rankdata(preds[:, i], axis=1)
            g, p = g - g.mean(), p - p.mean(1, keepdims=True)
            size = np.sqrt((g ** 2).sum() * (p ** 2).sum(1))
            out[b] = 100 * np.where(size > 0, (p @ g) / np.where(size > 0, size, 1), 0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", default=[next((d for d in ("outputs/M", "results/dual_pooling/outputs/M") if os.path.isdir(d)), "outputs/M")])
    ap.add_argument("--ref", default="V3")
    ap.add_argument("--vs", nargs="+", default=["A", "P"])
    ap.add_argument("--models", nargs="+", default=["helabert_small_new", "helabert_base"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--tail", default="", help="ending of the head folders, e.g. _n250")
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--data", default=next((d for d in ("repo/data/sinhala-glue", "data/sinhala-glue") if os.path.isdir(d)), None))
    a = ap.parse_args()
    heads, scores, jobs, keys, worst = [a.ref, *a.vs], {}, [], [], 0.0
    for t, task in enumerate(a.tasks):
        path, needed, label = TASKS[task]
        gold = pd.read_csv(os.path.join(a.data, path), sep="\t").dropna(subset=needed)[label].tolist()
        names, preds, cols = sorted(set(gold)), [], []
        for model in a.models:
            for head in heads:
                found = [f for d in a.folders for f in glob.glob(os.path.join(glob.escape(os.path.join(d, f"head_{head}{a.tail}", model, task)), "results.json"))]
                assert len(found) == 1, (task, model, head, found)
                with open(found[0]) as f:
                    runs = json.load(f)["runs"]
                for run in runs:
                    with open(os.path.join(os.path.dirname(found[0]), run.get("dir", f"run{run['run']}"), "test_predictions.json")) as f:
                        pred = json.load(f)["pred"]
                    assert len(pred) == len(gold)
                    s = (stats.spearmanr(gold, pred)[0] if len(set(pred)) > 1 else 0.0) if task == "sts" else f1_score(gold, pred, average="macro")
                    worst = max(worst, abs(s - run["test"]["spearman_corr" if task == "sts" else "macro_f1"]))
                    scores.setdefault((model, task, head), {})[run["run"]] = 100 * s
                    preds.append(pred if task == "sts" else [names.index(p) for p in pred])
                    cols.append((model, task, head, run["run"]))
        g = np.array(gold, float) if task == "sts" else np.array([names.index(x) for x in gold])
        jobs += [(task != "sts", g, np.array(preds), a.reps // 4, [7, t, part]) for part in range(4)]
        keys += [cols] * 4
        print(f"{task}: {len(gold)} test rows, {len(cols)} runs")
    print(f"largest difference between these scores and the recorded ones: {worst:.1e}\n")
    boot = {}                                                                                # every task's draws, in the same order for all its columns
    with ProcessPoolExecutor(min(8, len(jobs))) as ex:
        for cols, x in zip(keys, ex.map(drawn, jobs)):
            for j, c in enumerate(cols):
                boot.setdefault(c, []).append(x[:, j])
    boot = {c: np.concatenate(v) for c, v in boot.items()}
    for model in a.models:
        for task in a.tasks:
            print(f"{model:19s} {task:4s} " + "  ".join(f"{h} {np.mean(list(scores[model, task, h].values())):.2f} ({len(scores[model, task, h])})" for h in heads))
    print()
    for head in a.vs:
        for title, tasks in ("all tasks", a.tasks), ("without STS", [t for t in a.tasks if t != "sts"]):
            if not tasks or title == "without STS" and len(tasks) == len(a.tasks):
                continue
            cells = [(m, t) for m in a.models for t in tasks]
            both = {c: sorted(scores[(*c, a.ref)].keys() & scores[(*c, head)].keys()) for c in cells}
            d = {c: np.array([scores[(*c, a.ref)][i] - scores[(*c, head)][i] for i in both[c]]) for c in cells}
            mean = float(np.mean([x.mean() for x in d.values()]))
            runs = sorted(set.intersection(*map(set, both.values())))
            if len(runs) < 2:
                assert len(a.models) == 2, "encoders without shared runs: only for two of them"
                x, y = (np.array([np.mean([d[m, t][both[m, t].index(i)] for t in tasks]) for i in sorted(set.intersection(*(set(both[m, t]) for t in tasks)))]) for m in a.models)
                w = stats.ttest_ind(x, -y, equal_var=False)
                lo, hi = w.confidence_interval()
                text = f"over {len(x)} and {len(y)} runs {(x.mean() + y.mean()) / 2:+.2f} [{lo / 2:+.2f}, {hi / 2:+.2f}], Welch p {w.pvalue:.2g}, ahead in {(x > 0).sum()} and {(y > 0).sum()}"
            else:
                v = np.array([np.mean([d[c][both[c].index(i)] for c in cells]) for i in runs])
                half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                text = f"over {len(runs)} runs {v.mean():+.2f} [{v.mean() - half:+.2f}, {v.mean() + half:+.2f}], paired t p {stats.ttest_1samp(v, 0)[1]:.2g}, Wilcoxon p {stats.wilcoxon(v)[1]:.4f}, ahead in {(v > 0).sum()}"
            if len(runs) > 1 and any(len(x) != len(runs) for x in d.values()):
                u = np.array([x.var(ddof=1) / len(x) for x in d.values()])
                df = u.sum() ** 2 / sum(w ** 2 / (len(x) - 1) for w, x in zip(u, d.values()))
                se = np.sqrt(u.sum()) / len(cells)
                text += f"; every run [{mean - stats.t.ppf(.975, df) * se:+.2f}, {mean + stats.t.ppf(.975, df) * se:+.2f}] p {2 * stats.t.sf(abs(mean) / se, df):.2g}"
            b = np.mean([np.mean([boot[(*c, a.ref, i)] - boot[(*c, head, i)] for i in both[c]], axis=0) for c in cells], axis=0)
            lo, hi = np.percentile(b, [2.5, 97.5])
            text += f"; over the test rows [{lo:+.2f}, {hi:+.2f}] p {(1 + (np.abs(b - mean) >= abs(mean)).sum()) / (len(b) + 1):.2g}"
            print(f"{a.ref} - {head}, {title} ({len(cells)} cells, ahead in {sum(x.mean() > 0 for x in d.values())}): {mean:+.2f}; {text}")


if __name__ == "__main__":
    main()
