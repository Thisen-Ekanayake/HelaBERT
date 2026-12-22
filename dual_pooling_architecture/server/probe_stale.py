#!/usr/bin/env python3
"""Do the weights of the shallow streams go stale in fine-tuning? (WORKLOG, H16)
The logits of an EM head with token streams at several depths are a sum over [CLS] and the depths, z = sum_g z_g. On the dev rows
the best re-weighting sum_g w_g z_g + b (lowest log loss) is fitted, before and after fine-tuning. w_g = 1 for all g (up to one common
factor) means that the head's weights are right for the features; w_g below the last layer's means that depth g counts too much.
Also cross-fitted (two halves, 20 times): dev macro F1 and calibrated log loss of the head as it is and of the re-weighted one.

Usage: probe_stale.py --model eval/models/helabert_small_new --tasks old,category --head L_emb_mid --runs 3"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import log_softmax  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from transformers import AutoModel, AutoTokenizer, logging  # noqa: E402

from lab import ROOT, Batcher, Net, Task, groups, seed_all, train_run  # noqa: E402
from lab_heads import build_head  # noqa: E402

logging.set_verbosity_error()


@torch.no_grad()
def parts(net, ids, batcher, budget):
    """(rows, groups, C) logit contributions, and the group names."""
    net.eval()
    h = net.head
    S = 2 if h.pair else 1
    depth = [str(d) for d in h.tok for _ in range(S)] + [f"rel {d}" for d in h.rel for _ in range(S)]     # one per stream
    names = ["cls"] * h.n_cls + [g for g, d in zip(depth, h.dims) for _ in range(d)]
    names += [depth[int(j)] for j in h.query for _ in range(h.K * h.dims[int(j)])]
    names = np.array(names)
    G = list(dict.fromkeys(names))
    sel = [torch.tensor(np.flatnonzero(names == g), device="cuda") for g in G]
    out = np.zeros((len(ids), len(G), h.C))
    for g in groups([len(x) for x in ids], budget):
        x, mask, ma, mb = batcher([ids[i] for i in g])
        with torch.autocast("cuda", dtype=torch.float16):
            o = net.encoder(input_ids=x, attention_mask=mask, output_hidden_states=h.needs_layers)
        f = (h.features(o.hidden_states if h.needs_layers else o.last_hidden_state, ma, mb) - h.mu) / h.sd
        out[g] = torch.stack([f[:, i] @ h.out.weight[:, i].T for i in sel], 1).double().cpu().numpy()
    return out, G


def fit(y, Z, free):
    """Lowest log loss of sum_g w_g Z_g + b; free=False: one common w."""
    n, G, C = Z.shape
    X = Z if free else Z.sum(1, keepdims=True)
    T = np.eye(C)[y]

    def loss(p):
        lp = log_softmax(np.tensordot(X, p[:X.shape[1]], (1, 0)) + p[X.shape[1]:], -1)
        g = (np.exp(lp) - T) / n
        return -(lp * T).sum() / n, np.r_[np.einsum("nc,ngc->g", g, X), g.sum(0)]
    p = minimize(loss, np.r_[np.ones(X.shape[1]), np.zeros(C)], jac=True, method="L-BFGS-B").x
    return p[:X.shape[1]], p[X.shape[1]:]


def crossfit(y, Z):
    rng, res = np.random.default_rng(0), {"as it is": [], "re-weighted": []}
    for _ in range(20):
        perm = rng.permutation(len(y))
        for s, e in ((perm[::2], perm[1::2]), (perm[1::2], perm[::2])):
            for name, free in (("as it is", False), ("re-weighted", True)):
                w, b = fit(y[s], Z[s], free)
                X = Z[e] if free else Z[e].sum(1, keepdims=True)
                z = np.tensordot(X, w, (1, 0)) + b
                res[name].append((f1_score(y[e], z.argmax(1), average="macro"), -log_softmax(z, -1)[np.arange(len(e)), y[e]].mean()))
    return {k: np.mean(v, 0) for k, v in res.items()}


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True)
ap.add_argument("--tasks", default="old,category")
ap.add_argument("--head", default="L_emb_mid")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--budget", type=int, default=8192)
a = ap.parse_args()
a.model_name, a.eval0, a.start_only, a.test, a.keep_net = os.path.basename(a.model), False, False, False, True
path = os.path.join(ROOT, a.model)
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
enc = AutoModel.from_pretrained(path, add_pooling_layer=False)
H, batcher = enc.config.hidden_size, Batcher(tok)
for name in a.tasks.split(","):
    t = Task(name, tok)
    for r in range(a.runs):
        tr, dv = t.split(r)
        ids, y = [t.ids[i] for i in dv], t.y[dv]
        seed_all(777)
        net = Net(copy.deepcopy(enc), build_head(a.head, H, t.n_labels, t.pair, enc.config)).cuda()
        net.head.warm_start(net, [t.ids[i] for i in tr], t.y[tr], batcher, t, a.budget * 2)
        for when in ("start", "trained"):
            if when == "trained":
                net = train_run(enc, H, tok, t, a.head, r, 777, a)["net"]                          # the model after the last step
            Z, G = parts(net, ids, batcher, a.budget * 4)
            w, _ = fit(y, Z, True)
            cf = crossfit(y, Z)
            print(f"{name} {a.head} run {r} {when:8s} weight / last layer's: " + " ".join(f"{g} {v / w[G.index('1.0')]:+.2f}" for g, v in zip(G, w))
                  + " | sd of the part: " + " ".join(f"{g} {(Z[:, i] - Z[:, i].mean(1, keepdims=True)).std():.2f}" for i, g in enumerate(G))
                  + " | cross-fitted F1 (log loss): " + "  ".join(f"{k} {100 * v[0]:.2f} ({v[1]:.4f})" for k, v in cf.items()), flush=True)
        del net
        torch.cuda.empty_cache()
