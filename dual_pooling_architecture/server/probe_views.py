#!/usr/bin/env python3
"""Which pooled summaries of the frozen pretrained encoder carry label information? Closed-form probes, dev only.

For every train row of a Sinhala-GLUE sentence task, the pretrained encoder (no fine-tuning) gives, per layer, the
[CLS] state c, the mean of all content tokens (joint), and the means of segment a and segment b. A linear classifier
is then fitted in closed form on the train part of each of the protocol's dev splits (random_state 777 i) and scored
on the dev part: linear discriminant analysis with the within-class covariance shrunk towards a multiple of the
identity (classification), or ridge regression (STS). The shrinkage is the best of a fixed grid by the mean over the
splits, chosen the same way for every feature set. The test set is never loaded into the probe.

Usage: python probe_views.py --model eval/models/helabert_small_new --tasks sa,nhp,sts,old [--out probe.json]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "eval"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from transformers.utils import logging as hf_logging  # noqa: E402

import run_sinhala_glue as R  # noqa: E402
from dual_pooling_head import special_token_ids  # noqa: E402

hf_logging.set_verbosity_error()
GRID = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 0.9]
DATA = {"sa": R.data_sa, "nhp": R.data_nhp, "sts": R.data_sts, "old": R.data_old}


def segments(ids, mask, special, sep):
    """content mask, and the content masks of segment a (up to the first [SEP]) and b (after it)."""
    content = mask.bool() & ~torch.isin(ids, special)
    after = (torch.cumsum((ids == sep).int(), 1) - (ids == sep).int()) > 0
    return content, content & ~after, content & after


@torch.no_grad()
def extract(model_dir, train, batch=64):
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    R.check_framing(tok, model_dir)
    enc = AutoModel.from_pretrained(model_dir, add_pooling_layer=False).cuda().eval()
    special = torch.tensor(special_token_ids(tok)).cuda()
    pair = "text_a" in train.columns
    texts = ((train["text_a"].astype(str).tolist(), train["text_b"].astype(str).tolist()) if pair
             else (train["text"].astype(str).tolist(),))
    ids = tok(*texts, truncation=True, max_length=512)["input_ids"]
    order = np.argsort([len(x) for x in ids])
    out = None
    for s in range(0, len(ids), batch):
        idx = order[s:s + batch]
        n = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), n), tok.pad_token_id)
        m = torch.zeros((len(idx), n), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            m[r, :len(ids[i])] = 1
        x, m = x.cuda(), m.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            hs = enc(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states
        masks = segments(x, m, special, tok.sep_token_id)
        h = torch.stack(hs, 1).float()  # (B, L+1, n, H)
        feats = [h[:, :, 0]]
        for mk in masks:
            w = mk[:, None, :, None].float()
            feats.append((h * w).sum(2) / w.sum(2).clamp(min=1))
        f = torch.stack(feats, 2).cpu()  # (B, L+1, 4, H): c, joint, a, b
        if out is None:
            out = torch.empty((len(ids),) + f.shape[1:])
        out[idx] = f
    return out, pair


def fit_predict(Xtr, ytr, Xte, n_cls):
    """Predictions for every shrinkage of GRID: class scores (LDA) or values (ridge, n_cls = 0)."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    n, d = Xtr.shape
    if n_cls:
        Y = torch.nn.functional.one_hot(ytr, n_cls).double()
        M = (Y.T @ Xtr) / Y.sum(0)[:, None]                                      # class means
        Z = Xtr - M[ytr]
        S = Z.T @ Z / (n - n_cls)
    else:
        S = Xtr.T @ Xtr / n
        r = Xtr.T @ (ytr - ytr.mean()) / n
    ev, V = torch.linalg.eigh(S)
    tr = ev.clamp(min=0).mean()
    res = []
    for lam in GRID:
        inv = 1 / ((1 - lam) * ev.clamp(min=0) + lam * tr)
        if n_cls:
            W = (V * inv) @ (V.T @ M.T)                                           # (d, K)
            b = -0.5 * (M.T * W).sum(0) + torch.log(Y.mean(0))
            res.append((Xte @ W + b).cpu().numpy())
        else:
            res.append((Xte @ ((V * inv) @ (V.T @ r)) + ytr.mean()).cpu().numpy())
    return res


def score(pred, y, n_cls):
    return f1_score(y, pred.argmax(1), average="macro") if n_cls else spearmanr(y, pred)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="sa,nhp,sts,old")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    report = {}
    for task in a.tasks.split(","):
        train, _, _ = DATA[task]()
        lab = R.TASK_CFG[task][1]
        n_cls = R.TASK_CFG[task][2] if task != "sts" else 0
        y = np.array([lab.index(v) for v in train["labels"]] if lab else train["labels"].tolist())
        X, pair = extract(os.path.join(ROOT, a.model), train)
        L = X.shape[1] - 1
        X = X.double()
        c, j, pa, pb = (X[:, :, k] for k in range(4))
        mid = max(1, round(L * 0.5))
        sets = {"c": lambda l: [c[:, l]], "joint": lambda l: [j[:, l]], "c+joint": lambda l: [c[:, l], j[:, l]]}
        if pair:
            sets.update({
                "a": lambda l: [pa[:, l]], "b": lambda l: [pb[:, l]], "a,b": lambda l: [pa[:, l], pb[:, l]],
                "|a-b|,a*b": lambda l: [(pa[:, l] - pb[:, l]).abs(), pa[:, l] * pb[:, l]],
                "a,b,|a-b|,a*b": lambda l: [pa[:, l], pb[:, l], (pa[:, l] - pb[:, l]).abs(), pa[:, l] * pb[:, l]],
                "c,a,b,|a-b|,a*b": lambda l: [c[:, l], pa[:, l], pb[:, l], (pa[:, l] - pb[:, l]).abs(),
                                              pa[:, l] * pb[:, l]]})
        rows = {}
        splits = [train_test_split(np.arange(len(train)), test_size=0.2, random_state=777 * i)
                  for i in range(a.splits)]
        for name, f in sets.items():
            for l in sorted({mid, L - 1, L}):
                F = torch.cat(f(l), 1).cuda()
                S = np.zeros((len(splits), len(GRID)))
                for i, (tr, dv) in enumerate(splits):
                    yt = torch.tensor(y[tr]).cuda()
                    P = fit_predict(F[tr], yt if n_cls else yt.double(), F[dv], n_cls)
                    S[i] = [score(p, y[dv], n_cls) for p in P]
                k = S.mean(0).argmax()
                rows[f"{name}@{l}"] = {"dev": float(S[:, k].mean()), "std": float(S[:, k].std()), "shrink": GRID[k]}
                del F
        report[task] = rows
        print(f"\n### {os.path.basename(a.model)} / {task} (dev, x100; layers {mid}, {L - 1}, {L})")
        for name in sets:
            print(f"{name:18s} " + "  ".join(f"{100 * rows[f'{name}@{l}']['dev']:6.2f}" for l in sorted({mid, L - 1, L})),
                  flush=True)
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
