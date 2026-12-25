#!/usr/bin/env python3
"""Paired bootstrap over test examples for the dual pooling head comparisons (ablation_plan.md, section 4).

    python bootstrap.py outputs/T1 outputs/T2 [--ref head_F] [--vs head_A head_J ...] [--reps 10000] [--seed 0]

Reads every <tier>/<head dir>/<model>/<task>/results.json under the given folders (summarize.read), and each
run's test predictions (<run dir>/test_predictions.json; with the restart rule, the kept attempt's dir). The
test labels come from the runner's own data loaders (eval/run_sinhala_glue.py), and every run's test score is
recomputed and checked against results.json before anything else.

For each model, task and comparison ref - other (over the split runs both heads have, matched by run index):
  - mean difference of the test metric (macro F1; Spearman for STS) over the runs, as summarize.py prints it;
  - t: the paired t-test over the runs (95% t-interval, two-sided p). It covers training randomness (dev split,
    seed) on this one test set;
  - boot: --reps resamples of the test set with replacement, the same resample for every head and run; on each,
    the mean over the runs of (ref - other). Percentile 95% interval, and the two-sided p of the shifted
    bootstrap, (1 + #{|d_b - d| >= |d|}) / (reps + 1). It covers test-set sampling for these trained models;
  - runs: per run, the same bootstrap within that run alone; how many runs show a difference at p < 0.05 with
    ref better / other better;
  - Holm: p-values adjusted with Holm's step-down method within a family = one comparison (ref - other) over
    all models and tasks given, separately for t and boot.
Scores in percent (x 100). Single-threaded numpy (OMP/OPENBLAS threads set to 2) so a running job is not slowed.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from summarize import read  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER_DIR = os.environ.get("RUNNER_DIR") or next(
    d for d in (os.path.join(HERE, "repo/eval"), os.path.join(HERE, "../../eval"), HERE)
    if os.path.isfile(os.path.join(d, "run_sinhala_glue.py")))


# ------------------------------------------------------------------ metrics on weighted resamples
# Row b of W holds how often each test example is drawn in resample b, so a resample's metric is the metric of
# the data with example i repeated W[b, i] times.

class Ranks:
    """Average ranks (ties averaged, as scipy.stats.spearmanr) of v's values in each resample."""

    def __init__(self, v):
        self.order = np.argsort(v, kind="mergesort")
        vs = np.asarray(v)[self.order]
        new = np.r_[True, vs[1:] != vs[:-1]]
        self.starts = np.flatnonzero(new)  # first sorted position of each distinct value
        group_sorted = np.cumsum(new) - 1
        self.group = np.empty(len(v), dtype=np.int64)
        self.group[self.order] = group_sorted  # distinct-value index of each example

    def __call__(self, W):
        wg = np.add.reduceat(W[:, self.order], self.starts, axis=1)  # draws per distinct value
        rank_g = np.cumsum(wg, axis=1) - (wg - 1) / 2.0  # positions s+1..s+k average to s + (k+1)/2
        return rank_g[:, self.group]


def w_pearson(x, y, W):
    n = W.sum(axis=1, keepdims=True)
    dx = x - (W * x).sum(axis=1, keepdims=True) / n
    dy = y - (W * y).sum(axis=1, keepdims=True) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W * dx * dy).sum(axis=1) / np.sqrt((W * dx * dx).sum(axis=1) * (W * dy * dy).sum(axis=1))


class MacroF1:
    """sklearn's f1_score(average='macro') over the labels of gold and predictions (zero_division 0)."""

    def __init__(self, gold, pred):
        labels = sorted(set(gold) | set(pred), key=str)
        g = np.array([labels.index(x) for x in gold])
        p = np.array([labels.index(x) for x in pred])
        self.masks = [(((g == k) & (p == k)).astype(float), ((g != k) & (p == k)).astype(float),
                       ((g == k) & (p != k)).astype(float)) for k in range(len(labels))]

    def __call__(self, W):
        f1 = []
        for tp_m, fp_m, fn_m in self.masks:
            tp, fp, fn = W @ tp_m, W @ fp_m, W @ fn_m
            den = 2 * tp + fp + fn
            f1.append(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0))
        return np.mean(f1, axis=0)


class Spearman:
    def __init__(self, gold_ranks, pred):
        self.gold_ranks, self.pred_ranks = gold_ranks, Ranks(np.asarray(pred, dtype=float))

    def __call__(self, W, gold_r=None):
        r = w_pearson(self.gold_ranks(W) if gold_r is None else gold_r, self.pred_ranks(W), W)
        return np.where(np.isfinite(r), r, 0.0)  # a constant prediction (a collapsed run, lab only) has no correlation


# ------------------------------------------------------------------ statistics

def holm(ps):
    """Holm step-down adjusted p-values (NaN kept as NaN, not counted)."""
    idx = [i for i, p in enumerate(ps) if not math.isnan(p)]
    m, out, run = len(idx), list(ps), 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def boot_p(d_boot, d_obs):
    if np.isnan(d_boot).any() or math.isnan(d_obs):
        return float("nan")
    return (1 + int(np.sum(np.abs(d_boot - d_obs) >= abs(d_obs)))) / (len(d_boot) + 1)


def t_test(d):
    n = len(d)
    m = float(np.mean(d))
    if n < 2:
        return m, float("nan"), float("nan"), float("nan")
    sd = float(np.std(d, ddof=1))
    if sd == 0:
        return m, m, m, 0.0 if m != 0 else 1.0
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return m, m - half, m + half, float(2 * stats.t.sf(abs(m) / (sd / math.sqrt(n)), n - 1))


def fmt_p(p):
    return "-" if math.isnan(p) else (f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}")


def compare(a):
    """One dict per (model, task, other head) for the options of main(): folders, ref, vs, reps, seed, chunk, tasks, models, first.
    a.shared (final_tables.py): the same resamples of a task's test rows for every model, and the resampled and per-run differences
    are returned too ("d_boot", "d_runs"), so that they can be averaged over models and tasks.
    a.clusters {task: cluster of every test row, 0, 1, ...}: rows that share a text are drawn together."""
    sys.path.insert(0, RUNNER_DIR)
    import run_sinhala_glue as rsg  # the runner's loaders and the harness's metric functions
    loaders = {"sa": rsg.data_sa, "old": rsg.data_old, "nhp": rsg.data_nhp, "sts": rsg.data_sts}
    gold_of = {}

    res = read(a.folders, a.first)
    rows = []  # one per (model, task, other)
    for (model, task) in sorted(res):
        heads = res[(model, task)]
        if a.ref not in heads or (a.models and model not in a.models) or (a.tasks and task not in a.tasks):
            continue
        others = [h for h in sorted(heads) if h != a.ref and (a.vs is None or h in a.vs)]
        if not others or task not in loaders:
            continue
        if task not in gold_of:
            gold_of[task] = list(loaders[task]()[2])
        gold = gold_of[task]
        n = len(gold)
        metric = heads[a.ref][0]["metric"]
        reg = metric == "spearman_corr"
        harness = (lambda g, p: rsg.spearman_corr(g, p) if len(set(p)) > 1 else 0.0) if reg else rsg.macro_f1
        gold_ranks = Ranks(np.asarray(gold, dtype=float)) if reg else None

        # every needed (head, run): predictions of the kept attempt, test score checked against results.json
        fns, obs, preds = {}, {}, {}
        for h in [a.ref] + others:
            r, task_dir = heads[h]
            for x in r["runs"]:
                with open(os.path.join(task_dir, x.get("dir", f"run{x['run']}"), "test_predictions.json")) as f:
                    pred = json.load(f)["pred"]
                if len(pred) != n:
                    raise SystemExit(f"{h}/{model}/{task} run {x['run']}: {len(pred)} predictions, {n} labels")
                score = float(harness(gold, pred))
                if not abs(score - x["test"][metric]) < 1e-6:
                    raise SystemExit(f"{h}/{model}/{task} run {x['run']}: recomputed {metric} {score} != "
                                     f"results.json {x['test'][metric]}")
                key = (h, x["run"])
                obs[key], preds[key] = 100 * score, pred
                fns[key] = Spearman(gold_ranks, pred) if reg else MacroF1(gold, pred)

        shared = getattr(a, "shared", False)
        rng = np.random.default_rng([a.seed, zlib.crc32((task if shared else f"{model}/{task}").encode())])
        boot = defaultdict(list)
        c = getattr(a, "clusters", {}).get(task)
        m = n if c is None else int(max(c)) + 1
        checked = False
        for start in range(0, a.reps, a.chunk):
            W = rng.multinomial(m, np.full(m, 1.0 / m), size=min(a.chunk, a.reps - start)).astype(np.float64)
            W = W if c is None else W[:, c]
            gold_r = gold_ranks(W) if reg else None
            for key, fn in fns.items():
                boot[key].append(100 * (fn(W, gold_r) if reg else fn(W)))
            if not checked:  # the vectorised metric equals the harness's metric on the expanded resample
                for b in range(3):
                    idx = np.repeat(np.arange(n), W[b].astype(np.int64))
                    for key in list(fns)[:4]:
                        direct = 100 * float(harness([gold[i] for i in idx], [preds[key][i] for i in idx]))
                        if not abs(direct - boot[key][0][b]) < 1e-7:
                            raise SystemExit(f"{model}/{task} {key}: bootstrap metric {boot[key][0][b]} != "
                                             f"harness {direct}")
                checked = True
        boot = {k: np.concatenate(v) for k, v in boot.items()}

        ref_runs = {x["run"] for x in heads[a.ref][0]["runs"]}
        for h in others:
            common = sorted(ref_runs & {x["run"] for x in heads[h][0]["runs"]})
            if not common:
                continue
            d_obs = [obs[(a.ref, i)] - obs[(h, i)] for i in common]
            d_boot_runs = [boot[(a.ref, i)] - boot[(h, i)] for i in common]
            mean, lo, hi, p_t = t_test(d_obs)
            d_boot = np.mean(d_boot_runs, axis=0)
            p_runs = [boot_p(db, do) for db, do in zip(d_boot_runs, d_obs)]
            rows.append({"model": model, "task": task, "metric": metric, "n": n, "other": h, "runs": len(common),
                         "ref_mean": float(np.mean([obs[(a.ref, i)] for i in common])),
                         "other_mean": float(np.mean([obs[(h, i)] for i in common])),
                         "mean": mean, "t_lo": lo, "t_hi": hi, "p_t": p_t,
                         "b_lo": float(np.percentile(d_boot, 2.5)), "b_hi": float(np.percentile(d_boot, 97.5)),
                         "p_b": boot_p(d_boot, mean),
                         **({"d_boot": d_boot, "d_runs": dict(zip(common, d_obs))} if shared else {}),
                         "sig_ref": sum(p < 0.05 and do > 0 for p, do in zip(p_runs, d_obs)),
                         "sig_other": sum(p < 0.05 and do < 0 for p, do in zip(p_runs, d_obs))})

    for key in ("p_t", "p_b"):  # Holm within each family: one comparison over all models and tasks
        fam = defaultdict(list)
        for i, r in enumerate(rows):
            fam[r["other"]].append(i)
        for idx in fam.values():
            for i, p in zip(idx, holm([rows[i][key] for i in idx])):
                rows[i][key + "_holm"] = p
    return rows


def by_encoder(rows):
    """The mean over the rows of encoders that share no runs (8.43): each run averaged over its encoder's rows, the variances of the encoders' means added, degrees of
    freedom of Welch and Satterthwaite. Returns mean, 95% interval, p, and the runs of all encoders."""
    parts = []
    for m in sorted({r["model"] for r in rows}):
        mine = [r["d_runs"] for r in rows if r["model"] == m]
        shared = sorted(set.intersection(*map(set, mine)))
        if len(shared) < 2:
            return (float("nan"),) * 4 + ([],)
        d = np.array([np.mean([x[i] for x in mine]) for i in shared])
        parts.append((len(mine) / len(rows), d, [(m, i) for i in shared]))
    mean = float(sum(w * d.mean() for w, d, _ in parts))
    v = np.array([w * w * d.var(ddof=1) / len(d) for w, d, _ in parts])
    if not v.sum() > 0:
        return mean, mean, mean, 0.0 if mean else 1.0, sum((x for *_, x in parts), [])
    se, df = math.sqrt(v.sum()), v.sum() ** 2 / sum(u * u / (len(d) - 1) for u, (_, d, _) in zip(v, parts))
    return (mean, *(mean + k * stats.t.ppf(0.975, df) * se for k in (-1, 1)), float(2 * stats.t.sf(abs(mean) / se, df)), sum((x for *_, x in parts), []))


def pooled(rows):
    """The mean difference over several rows of compare() with a.shared, tested once (ablation_plan.md 8.5): a paired t over the run
    indices all rows have, each run averaged over the rows, and a bootstrap over the test rows that the encoders share.
    p_all: if the rows have different runs, a test that uses every run (8.22): the variance of the mean is the sum of s^2 / n over the
    rows, with the degrees of freedom of Welch and Satterthwaite."""
    runs = sorted(set.intersection(*(set(r["d_runs"]) for r in rows)))
    if len(runs) < 2 and len({r["model"] for r in rows}) > 1:
        m, lo, hi, p_t, runs = by_encoder(rows)
    else:
        m, lo, hi, p_t = t_test([float(np.mean([r["d_runs"][i] for r in rows])) for i in runs])
    boot, obs = np.mean([r["d_boot"] for r in rows], axis=0), float(np.mean([r["mean"] for r in rows]))
    a_lo, a_hi, p_all = lo, hi, p_t
    if any(set(r["d_runs"]) != set(runs) for r in rows):
        d = [np.array(list(r["d_runs"].values())) for r in rows]
        v = np.array([x.var(ddof=1) / len(x) for x in d])
        se, df = math.sqrt(v.sum()) / len(d), v.sum() ** 2 / sum(u * u / (len(x) - 1) for u, x in zip(v, d))
        a_lo, a_hi, p_all = (*(obs + k * stats.t.ppf(0.975, df) * se for k in (-1, 1)), 2 * stats.t.sf(abs(obs) / se, df))
    return {"mean": obs, "a_lo": a_lo, "a_hi": a_hi, "p_all": p_all, "cells": len(rows), "runs": len(runs), "t_mean": m, "t_lo": lo, "t_hi": hi, "p_t": p_t,
            "b_lo": float(np.percentile(boot, 2.5)), "b_hi": float(np.percentile(boot, 97.5)), "p_b": boot_p(boot, obs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ref", default="head_F")
    ap.add_argument("--vs", nargs="*", default=None, help="head dirs to compare with --ref (default: all others)")
    ap.add_argument("--models", nargs="*", help="only these models (the Holm families then cover them alone)")
    ap.add_argument("--tasks", nargs="*", help="only these tasks (likewise)")
    ap.add_argument("--first", type=int, default=0, help="only the first N runs of every head (default: all)")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=250, help="resamples per block (memory: chunk x test size)")
    a = ap.parse_args()
    rows = compare(a)

    print(f"Paired bootstrap, {a.reps} test resamples (seed {a.seed}); ref {a.ref}; folders {' '.join(a.folders)}."
          f"\nHolm families: one comparison over the {len({(r['model'], r['task']) for r in rows})} model x task "
          f"cells. 'runs sig.': runs whose own bootstrap gives p < 0.05, ref better / other better.")
    last = None
    for r in rows:
        if (r["model"], r["task"]) != last:
            last = (r["model"], r["task"])
            print(f"\n### {r['model']} / {r['task']} ({r['metric']}, x100, {r['n']} test examples)\n")
            print("| comparison | runs | mean | t 95% CI | p (t) | Holm p (t) | boot 95% CI | p (boot) | "
                  "Holm p (boot) | runs sig. |")
            print("|---|---|---|---|---|---|---|---|---|---|")
        print(f"| {a.ref} − {r['other']} | {r['runs']} | {r['mean']:+.2f} | [{r['t_lo']:+.2f}, {r['t_hi']:+.2f}] | "
              f"{fmt_p(r['p_t'])} | {fmt_p(r['p_t_holm'])} | [{r['b_lo']:+.2f}, {r['b_hi']:+.2f}] | "
              f"{fmt_p(r['p_b'])} | {fmt_p(r['p_b_holm'])} | {r['sig_ref']} / {r['sig_other']} |")


if __name__ == "__main__":
    main()
