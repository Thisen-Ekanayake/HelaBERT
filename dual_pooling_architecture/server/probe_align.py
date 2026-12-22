#!/usr/bin/env python3
"""Frozen-encoder probe for pair tasks: does aligning tokens before pooling add to comparing the pooled segments?

For every content token i of one segment, g_i = sum_j softmax_j(cos(h_i, h_j) / t) h_j over the other segment is its soft
match; the token-level relation features |h_i - g_i| and h_i * g_i are averaged over the segment (as the pooled relation
features of probe_views.py compare p_a with p_b). Scalars: mean, soft minimum and minimum over i of the best cosine.
Closed-form classifiers as in probe_views.py, dev splits only."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

import probe_views as V  # noqa: E402
from lab import Batcher, groups  # noqa: E402
from lab_heads import mean_pool  # noqa: E402


def align(h, m1, m2, t):
    """soft matches in segment 2 of the tokens of h (B, n, H), and each token's best cosine."""
    u = F.normalize(h, dim=-1)
    s = (u @ u.transpose(1, 2)).masked_fill(~m2[:, None, :], -1e4)
    return torch.softmax(s / t, -1) @ h, s.amax(-1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="nhp,sts")
    ap.add_argument("--t", type=float, default=0.05)
    a = ap.parse_args()
    path = os.path.join(V.ROOT, a.model)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    enc = AutoModel.from_pretrained(path, add_pooling_layer=False).cuda().eval()
    batcher, L = Batcher(tok), enc.config.num_hidden_layers
    for task in a.tasks.split(","):
        train, _, _ = V.DATA[task]()
        n_cls = V.R.TASK_CFG[task][2] if task != "sts" else 0
        y = np.array(train["labels"].tolist())
        ids = [np.array(x) for x in tok(train["text_a"].astype(str).tolist(), train["text_b"].astype(str).tolist(),
                                        truncation=True, max_length=512)["input_ids"]]
        X = {}
        for g in groups([len(x) for x in ids], 32768):
            x, mask, ma, mb = batcher([ids[i] for i in g])
            with torch.autocast("cuda", dtype=torch.float16):
                hs = enc(input_ids=x, attention_mask=mask, output_hidden_states=True).hidden_states
            for l in (0, L // 2, L):
                h = hs[l].float()
                ga, ca = align(h, ma, mb, a.t)
                gb, cb = align(h, mb, ma, a.t)
                pa, pb = mean_pool(h, ma), mean_pool(h, mb)
                f = {"a,b": [pa, pb], "pooled rel": [(pa - pb).abs(), pa * pb],
                     "token rel": [mean_pool((h - ga).abs(), ma), mean_pool(h * ga, ma),
                                   mean_pool((h - gb).abs(), mb), mean_pool(h * gb, mb)]}
                sc = []
                for c, m in ((ca, ma), (cb, mb)):
                    c = c.masked_fill(~m, 0)
                    n = m.sum(1).clamp(min=1)
                    low = c.masked_fill(~m, 9)
                    sc += [c.sum(1) / n, low.amin(1), (torch.softmax((-low / 0.1).masked_fill(~m, -1e4), 1) * c).sum(1)]
                f["scalars"] = [torch.stack(sc, 1)]
                for k, v in f.items():
                    v = torch.cat(v, 1)
                    X.setdefault((k, l), torch.empty(len(ids), v.shape[1], device="cuda"))[torch.tensor(g)] = v
        sets = [("a,b",), ("pooled rel",), ("token rel",), ("scalars",), ("a,b", "pooled rel"), ("a,b", "token rel"),
                ("a,b", "pooled rel", "token rel"), ("a,b", "pooled rel", "scalars")]
        print(f"\n### {os.path.basename(a.model)} / {task} (dev, x100; layers 0, {L // 2}, {L}, then a,b@{L} + the set @0)")
        splits = [train_test_split(np.arange(len(y)), test_size=0.2, random_state=777 * i) for i in range(3)]

        def dev(Fx):
            S = np.zeros((len(splits), len(V.GRID)))
            for i, (tr, dv) in enumerate(splits):
                yt = torch.tensor(y[tr]).cuda()
                S[i] = [V.score(p, y[dv], n_cls) for p in V.fit_predict(Fx[tr], yt if n_cls else yt.double(), Fx[dv], n_cls)]
            return 100 * S.mean(0).max()
        for s in sets:
            r = [dev(torch.cat([X[(k, l)] for k in s], 1).double()) for l in (0, L // 2, L)]
            r.append(dev(torch.cat([X[("a,b", L)], X[("pooled rel", L)]] + [X[(k, 0)] for k in s], 1).double()))
            print(f"{' + '.join(s):36s}" + "  ".join(f"{v:6.2f}" for v in r), flush=True)


if __name__ == "__main__":
    main()
