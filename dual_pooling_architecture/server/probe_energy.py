#!/usr/bin/env python3
"""How strongly can the encoder move the logits? For a head at its start: the norm of the logit gradient with respect to the
token states, |d(z_k - mean z)/dh| (the logit change per unit change of the states along the best direction), the start
logits' spread, and the eigenvalue spectrum of [CLS] (how many directions of c carry its variance)."""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from lab import ROOT, Batcher, Net, Task, seed_all  # noqa: E402
from lab_heads import build_head  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tasks", default="old,sts,nhp,sa")
ap.add_argument("--heads", default="A,P,F,EM,TBS")
a = ap.parse_args()
path = os.path.join(ROOT, a.model)
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
enc = AutoModel.from_pretrained(path, add_pooling_layer=False)
batcher, H = Batcher(tok), enc.config.hidden_size
for name in a.tasks.split(","):
    t = Task(name, tok)
    tr, dv = t.split(0)
    rows = [t.ids[i] for i in dv[:64]]
    for head in a.heads.split(","):
        seed_all(777)
        net = Net(copy.deepcopy(enc), build_head(head, H, t.n_labels, t.pair, enc.config)).cuda().eval()
        if getattr(net.head, "warm", False):
            net.head.warm_start(net, [t.ids[i] for i in tr], t.y[tr], batcher, t, 32768)
        x, mask, ma, mb = batcher(rows)
        with torch.no_grad():
            hs = [h.float() for h in net.encoder(input_ids=x, attention_mask=mask, output_hidden_states=True).hidden_states]
        last = hs[-1].clone().requires_grad_(True)
        z = net.head(hs[:-1] + [last] if net.head.needs_layers else last, ma, mb).float()
        zc = z - z.mean(1, keepdim=True) if z.shape[1] > 1 else z
        g = [torch.autograd.grad(zc[:, k].sum(), last, retain_graph=True)[0].flatten(1).norm(dim=1).mean().item()
             for k in range(z.shape[1])]
        extra = ""
        if head == "A":
            c = hs[-1][:, 0]
            e = torch.linalg.eigvalsh(torch.cov(c.T)).flip(0).clamp(min=0)
            extra = f"   [CLS] over 64 dev rows: norm {c.norm(dim=1).mean():.1f}, total variance {e.sum():.2f}, top 5 directions {e[:5].sum() / e.sum():.0%}"
        print(f"{name:4s} {head:5s} |dz/dh| {np.mean(g):8.4f}   sd of the start logits {zc.std(0).mean().item():7.4f}{extra}", flush=True)
        del net
