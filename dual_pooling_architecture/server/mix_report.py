#!/usr/bin/env python3
"""How should the start and the fine-tuned model be mixed? Offline, from the dev logits lab.py --avg saves along each run.

Mixing logits, (1 - a) f_start + a f_step, stands for averaging the weights (the
two agree while the weights move little). Rules compared, each with its checkpoint chosen by dev score as in the harness:
    raw        a = 1
    half       a = 1/2
    dev        a from {0, 1/4, 1/2, 3/4, 1} with the best dev score at every step
    loss       a in [0, 1] with the lowest dev loss at every step
    post       the step is the raw model's best one, then a in [0, 1] with the lowest dev loss (a step after training)
    pdev       as post, but a from {0, 1/4, 1/2, 3/4, 1} with the best dev score
    pcal       as pdev, but with the lowest calibrated dev loss: min over s > 0, b of the loss of s f + b
    stack      as post, but the dev loss is minimised over w0 f_start + w1 f_step + b with w0, w1 >= 0 (convex), and
               a = w1 / (w0 + w1): the overall scale, which only says how overconfident the logits are, is left out
Every rule (step and a) is chosen on one half of the dev rows and scored on the other half, both ways round, over 20 random
halvings; so no score below comes from rows that chose anything. `end` is the same without a choice of the step (last step).

Runs made with lab.py --mix also hold the dev logits of the real mixtures of the weights at the best checkpoint (chosen on all
dev rows, the same for every rule). A second table compares, with the same halvings, w = 1, w = 1/2, and w with the lowest
calibrated dev loss (what --mix does) or the best dev score, and the start (w = 0).

Usage: mix_report.py v3/logits [--tasks nhp,sa] [--heads EM2s,A]"""
import argparse
import collections
import glob
import os
import re

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import log_softmax
from scipy.stats import rankdata
from sklearn.metrics import f1_score

GRID = np.linspace(0, 1, 21)
NAME = re.compile(r"(.+?)_((?:sa|old|nhp|sts|category|source|style|sentiment)(?:-[0-9s]+)?)_(.+)_\d+_\d+\.npz$")


def macro(y, p, C):
    m = np.bincount(y * C + p, minlength=C * C).reshape(C, C)
    d = m.sum(0) + m.sum(1)
    return np.mean([2 * m[k, k] / d[k] for k in range(C) if d[k]])


def stack(y, f0, f1, reg):
    """a = w1 / (w0 + w1) of the best w0 f0 + w1 f1 + b, w >= 0. Logits are centred per row and scaled to unit spread first."""
    C = f0.shape[1]
    if reg:
        X = np.stack([f0[:, 0] - f0[:, 0].mean(), f1[:, 0] - f1[:, 0].mean()], 1)
        w = nnls(X, y - y.mean())[0]
    else:
        f0, f1 = (f - f.mean(1, keepdims=True) for f in (f0, f1))
        s0, s1 = f0.std() + 1e-9, f1.std() + 1e-9
        T = np.eye(C)[y]

        def loss(p):
            z = p[0] * f0 / s0 + p[1] * f1 / s1 + p[2:]
            lp = log_softmax(z, -1)
            g = (np.exp(lp) - T) / len(y)
            return -(lp * T).sum() / len(y), np.r_[(g * f0).sum() / s0, (g * f1).sum() / s1, g.sum(0)]
        p = minimize(loss, np.r_[.5, .5, np.zeros(C)], jac=True, method="L-BFGS-B", bounds=[(0, None)] * 2 + [(None, None)] * C).x
        w = p[:2] / (s0, s1)
    return w[1] / w.sum() if w.sum() > 0 else 1.0


def calibrated(y, z, reg):
    """min over s >= 0, b of the loss of s z + b."""
    if reg:
        r = np.corrcoef(y, z[:, 0])[0, 1]
        return y.var() * (1 - max(r, 0) ** 2)
    f = z - z.mean(1, keepdims=True)
    f, T, C = f / (f.std() + 1e-9), np.eye(z.shape[1])[y], z.shape[1]

    def loss(p):
        lp = log_softmax(p[0] * f + p[1:], -1)
        g = (np.exp(lp) - T) / len(y)
        return -(lp * T).sum() / len(y), np.r_[(g * f).sum(), g.sum(0)]
    return minimize(loss, np.r_[1., np.zeros(C)], jac=True, method="L-BFGS-B", bounds=[(0, None)] + [(None, None)] * C).fun


def spearman(y, z):
    a, b = rankdata(y), rankdata(z)
    return np.corrcoef(a, b)[0, 1]


def real_mixtures(y, w, Z, reg, halvings):
    """Cross-fitted scores (x100) of the rules for the weight w, given the outputs Z (weights, rows, C) of the real mixtures."""
    sc = lambda j, r: spearman(y[r], Z[j, r, 0]) if reg else macro(y[r], Z[j, r].argmax(-1), Z.shape[2])        # noqa: E731
    w, res, rng = list(w), collections.defaultdict(list), np.random.default_rng(0)
    for _ in range(halvings):
        perm = rng.permutation(len(y))
        for sel, ev in ((perm[::2], perm[1::2]), (perm[1::2], perm[::2])):
            for name, j in (("none", w.index(1)), ("half", w.index(.5)), ("start", w.index(0)),
                            ("loss", min(range(len(w)), key=lambda j: calibrated(y[sel], Z[j, sel], reg))),
                            ("score", max(range(len(w)), key=lambda j: sc(j, sel)))):
                res[name].append(sc(j, ev))
                if name == "loss":
                    res["w loss"].append(w[j] / 100)
    return {k: 100 * np.mean(v) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--tasks")
    ap.add_argument("--heads")
    ap.add_argument("--halvings", type=int, default=20)
    a = ap.parse_args()
    out, real = collections.defaultdict(list), collections.defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(a.folder, "*.npz"))):
        model, task, head = NAME.match(os.path.basename(fn)).groups()
        if (a.tasks and task not in a.tasks.split(",")) or (a.heads and head not in a.heads.split(",")):
            continue
        d = np.load(fn)
        y, L, steps = d["y"], d["logits"].astype(np.float64), d["steps"]
        if steps[0] != 0:
            continue
        reg = L.shape[2] == 1
        C = L.shape[2]
        y = y if reg else y.astype(int)
        if "mix_logits" in d:
            real[(model, task, head)].append(real_mixtures(y, d["mix_weights"], d["mix_logits"].astype(np.float64), reg, a.halvings))
        # score[step, a] and loss per row need the mixed logits once
        mix = np.stack([(1 - g) * L[:1] + g * L[1:] for g in GRID], 1)                           # steps, grid, rows, C
        if reg:
            loss = (mix[..., 0] - y) ** 2
            score = lambda i, j, r: spearman(y[r], mix[i, j, r, 0])                               # noqa: E731
        else:
            loss = -np.take_along_axis(log_softmax(mix, -1), y[None, None, :, None], -1)[..., 0]
            pred = mix.argmax(-1)
            assert abs(macro(y, pred[-1, -1], C) - f1_score(y, pred[-1, -1], average="macro")) < 1e-9
            score = lambda i, j, r: macro(y[r], pred[i, j, r], C)                                 # noqa: E731
        S, coarse, one, half = len(L) - 1, [0, 5, 10, 15, 20], 20, 10
        res = collections.defaultdict(list)
        rng = np.random.default_rng(0)
        for _ in range(a.halvings):
            perm = rng.permutation(len(y))
            for sel, ev in ((perm[::2], perm[1::2]), (perm[1::2], perm[::2])):
                T = {j: [score(i, j, sel) for i in range(S)] for j in coarse}
                Ls = loss[:, :, sel].mean(-1)                                                     # steps, grid
                i = int(np.argmax(T[one])); res["raw"].append(score(i, one, ev)); res["raw end"].append(score(S - 1, one, ev))
                j = int(Ls[i].argmin()); res["post"].append(score(i, j, ev))
                j = max(reversed(coarse), key=lambda j: T[j][i]); res["pdev"].append(score(i, j, ev))
                j = min(reversed(coarse), key=lambda j: calibrated(y[sel], mix[i, j, sel], reg))
                res["pcal"].append(score(i, j, ev)); res["a* pcal"].append(GRID[j] / 100)
                j = int(round(20 * stack(y[sel], L[0][sel], L[i + 1][sel], reg)))
                res["stack"].append(score(i, j, ev)); res["a* stack"].append(GRID[j] / 100)
                i = int(np.argmax(T[half])); res["half"].append(score(i, half, ev)); res["half end"].append(score(S - 1, half, ev))
                i, j = max(((i, j) for i in range(S) for j in coarse), key=lambda x: T[x[1]][x[0]])
                res["dev"].append(score(i, j, ev))
                j = max(coarse, key=lambda j: T[j][S - 1]); res["dev end"].append(score(S - 1, j, ev))
                js = Ls.argmin(1)
                i = max(range(S), key=lambda i: score(i, js[i], sel)); res["loss"].append(score(i, js[i], ev))
                res["loss end"].append(score(S - 1, js[S - 1], ev)); res["a* end"].append(GRID[js[S - 1]] / 100)
                res["start"].append(score(0, 0, ev))
        out[(model, task, head)].append({k: 100 * np.mean(v) for k, v in res.items()})
    cols = ["start", "raw", "half", "dev", "loss", "post", "pdev", "pcal", "a* pcal", "stack", "a* stack", "raw end", "half end", "loss end", "a* end"]
    print(f"{'(cross-fitted, x100)':42s}" + "".join(f"{c:>9s}" for c in cols))
    for (model, task, head), rows in sorted(out.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        print(f"{model.replace('helabert_', '') + ' ' + task + ' ' + head:36s} n={len(rows):<3d}"
              + "".join(f"{np.mean([r[c] for r in rows]):9.2f}" for c in cols))

    if real:
        cols = ["start", "none", "half", "loss", "w loss", "score"]
        print(f"\n{'(real mixtures, cross-fitted, x100)':42s}" + "".join(f"{c:>9s}" for c in cols) + f"{'loss - none':>20s}")
        for (model, task, head), rows in sorted(real.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            d = [r["loss"] - r["none"] for r in rows]
            print(f"{model.replace('helabert_', '') + ' ' + task + ' ' + head:36s} n={len(rows):<3d}"
                  + "".join(f"{np.mean([r[c] for r in rows]):9.2f}" for c in cols)
                  + f"{np.mean(d):+13.2f} ({sum(x > 0 for x in d)}/{len(d)})")


if __name__ == "__main__":
    main()
