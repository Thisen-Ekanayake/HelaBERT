#!/usr/bin/env python3
"""Frozen-encoder probe: does an attention view whose scores come from the mean view's own discriminant add information?

Sparse-evidence model (one informative token at an unknown place): the posterior that token i is the informative one is
softmax_i(delta . h_i), an E-step, with delta the class direction. Here delta is the closed-form (ridge) direction fitted on
the mean view, one per class, on the train part only. Token scores are standardised and multiplied by k (sharpness).
Feature sets, all classified in closed form (ridge_loo's leave-one-out choice of the penalty), dev splits only:
  mean            c, mean view
  +rand           c, mean view, attention view with random directions (control: same size, no label information)
  +em k           c, mean view, attention view with the class directions
  +lme k          c, mean view, the C log-mean-exp scores per segment only (C or 2C numbers)"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from lab import ROOT, Batcher, Task, groups  # noqa: E402
from lab_heads import mean_pool, ridge_loo  # noqa: E402


def segs(ma, mb, pair):
    return (ma, mb) if pair else (ma,)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="old,sa,nhp,sts")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--sharp", default="1,2,4")
    a = ap.parse_args()
    path = os.path.join(ROOT, a.model)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    enc = AutoModel.from_pretrained(path, add_pooling_layer=False).cuda().eval()
    batcher, H, K = Batcher(tok), enc.config.hidden_size, [float(k) for k in a.sharp.split(",")]
    for name in a.tasks.split(","):
        t = Task(name, tok)
        C, S, G = max(t.n_labels, 1), 2 if t.pair else 1, groups([len(x) for x in t.ids], 32768)
        y = torch.tensor(t.y).cuda()
        fit_y = y.float() if t.reg else y

        def run(g):
            x, mask, ma, mb = batcher([t.ids[i] for i in g])
            with torch.autocast("cuda", dtype=torch.float16):
                h = enc(input_ids=x, attention_mask=mask).last_hidden_state
            return h.float(), segs(ma, mb, t.pair), torch.tensor(g, device="cuda")
        M = torch.empty(len(y), (1 + S) * H, device="cuda")
        sq, cnt = torch.zeros(H, H, device="cuda"), 0
        for g in G:
            h, ms, i = run(g)
            M[i] = torch.cat([h[:, 0]] + [mean_pool(h, m) for m in ms], 1)
            v = torch.cat([(h - mean_pool(h, m)[:, None])[m] for m in ms])
            sq, cnt = sq + v.T @ v, cnt + len(v)
        cov = sq / cnt                                                     # covariance of tokens around their segment mean
        res = {}
        for r in range(a.runs):
            tr, dv = (torch.tensor(q, device="cuda") for q in t.split(r))
            W, _, _ = ridge_loo(M[tr], fit_y[tr], t.n_labels)
            D = {"em": W[:, H:].reshape(C, S, H), "rand": torch.randn(C, S, H, device="cuda") @ torch.linalg.cholesky(
                torch.linalg.inv(cov + 1e-3 * cov.diagonal().mean() * torch.eye(H, device="cuda"))).T}
            D = {k: d / torch.einsum("csh,hk,csk->cs", d, cov, d).clamp(min=1e-20).sqrt()[..., None] for k, d in D.items()}
            A = {(k, s): torch.empty(len(y), C * S * H, device="cuda") for k in D for s in K}
            Q = {(k, s): torch.empty(len(y), C * S, device="cuda") for k in D for s in K}
            for g in G:
                h, ms, i = run(g)
                for (k, s) in A:
                    p, q = [], []
                    for j, m in enumerate(ms):
                        z = (s * torch.einsum("bnh,ch->bcn", h, D[k][:, j])).masked_fill(~m[:, None], -1e9)
                        p.append(torch.einsum("bcn,bnh->bch", torch.softmax(z, -1), h).flatten(1))
                        q.append(torch.logsumexp(z, -1) - m.sum(1, keepdim=True).float().log())
                    A[(k, s)][i], Q[(k, s)][i] = torch.cat(p, 1), torch.cat(q, 1)
            sets = {"mean": M, **{f"+rand {s:g}": torch.cat([M, A[("rand", s)]], 1) for s in K},
                    **{f"+em {s:g}": torch.cat([M, A[("em", s)]], 1) for s in K},
                    **{f"+lme {s:g}": torch.cat([M, Q[("em", s)]], 1) for s in K}}
            for k, X in sets.items():
                w, b, _ = ridge_loo(X[tr], fit_y[tr], t.n_labels)
                res.setdefault(k, []).append(100 * t.score(t.y[dv.cpu().numpy()], (X[dv] @ w.T + b).float().cpu().numpy()))
        print(f"\n### {os.path.basename(a.model)} / {name} (frozen, dev x100, {a.runs} splits)")
        base = np.array(res["mean"])
        for k, v in res.items():
            d = np.array(v) - base
            print(f"{k:10s} {np.mean(v):6.2f}   {d.mean():+5.2f} ± {d.std(ddof=1) / len(d) ** .5:.2f}", flush=True)


if __name__ == "__main__":
    main()
