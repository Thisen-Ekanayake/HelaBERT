#!/usr/bin/env python3
"""Does the attention view look where people see the evidence? SOLD marks the offensive words of a tweet (rationales), which no
head is trained on. For the offensive dev tweets with both marked and unmarked words: the ROC AUC of the attention weights
against the marked words (a word's weight = the largest of its sub-tokens), averaged over tweets; 0.5 = no relation.
Heads: V1 (as published), F (v2.1) and EM heads (V3), at the start (random heads: mean of 10 initialisations) and after fine-tuning.
For an EM head, the attention of the class OFF."""
import argparse
import ast
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from transformers import AutoModel, AutoTokenizer, logging  # noqa: E402

from lab import ROOT, Batcher, Net, R, Task, seed_all, train_run  # noqa: E402
from lab_heads import build_head  # noqa: E402

logging.set_verbosity_error()
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--heads", default="V1,F,V3")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--budget", type=int, default=8192)
a = ap.parse_args()
a.model_name, a.eval0, a.start_only, a.test, a.keep_net = os.path.basename(a.model), False, False, False, True
path = os.path.join(ROOT, a.model)
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
enc = AutoModel.from_pretrained(path, add_pooling_layer=False)
H, batcher, t = enc.config.hidden_size, Batcher(tok), Task("old", tok)
rows = R.load("SOLD", "train").rename(columns={"label": "labels"}).dropna(subset=["text", "labels"]).reset_index(drop=True)
assert (rows["labels"] == "OFF").sum() == (t.y == 1).sum() and len(rows) == len(t.y)


def tweets(idx):
    """(token ids, word index of every sub-token, marked words) of the offensive tweets with marked and unmarked words."""
    out = []
    for i in idx:
        r = rows.iloc[i]
        mark = ast.literal_eval(r["rationales"]) if isinstance(r["rationales"], str) else r["rationales"]
        words = r["tokens"].split(" ")[:len(mark)]
        if r["labels"] != "OFF" or not 0 < sum(mark[:len(words)]) < len(words):
            continue
        ids, w = [tok.cls_token_id], [-1]
        for j, x in enumerate(words):
            p = tok(x, add_special_tokens=False)["input_ids"]
            ids, w = ids + p, w + [j] * len(p)
        out.append((np.array(ids[:511] + [tok.sep_token_id]), np.array(w[:511] + [-1]), np.array(mark[:len(words)])))
    return out


@torch.no_grad()
def auc(net, data):
    net.eval()
    v = []
    for s in range(0, len(data), 64):
        part = data[s:s + 64]
        x, mask, ma, mb = batcher([p[0] for p in part])
        with torch.autocast("cuda", dtype=torch.float16):
            h = net.encoder(input_ids=x, attention_mask=mask).last_hidden_state
        if hasattr(net.head, "query"):
            al = net.head.features(h, ma, mb, return_alpha=True)[1]["0"][:, 1]                      # class OFF
        elif hasattr(net.head, "W_token"):                                                         # the published head's softmax weights
            s1 = net.head.v(torch.tanh(net.head.W_cls(h[:, :1]) + net.head.W_token(h))).squeeze(-1).float() / h.shape[-1] ** 0.5
            al = torch.softmax(s1.masked_fill(~(ma | mb), -1e4), -1)
        else:
            al = net.head.head(h, ma | mb)[1]
        al = al.float().cpu().numpy()
        for k, (ids, w, mark) in enumerate(part):
            score = np.array([al[k, :len(w)][w == j].max(initial=0) for j in range(len(mark))])
            v.append(roc_auc_score(mark, score))
    return float(np.mean(v)), len(v)


for r in range(a.runs):
    tr, dv = t.split(r)
    data = tweets(dv)
    for head in a.heads.split(","):
        seed_all(777)
        net = Net(copy.deepcopy(enc), build_head(head, H, t.n_labels, t.pair, enc.config)).cuda()
        if getattr(net.head, "warm", False):
            net.head.warm_start(net, [t.ids[i] for i in tr], t.y[tr], batcher, t, a.budget * 2)
            a0, n = auc(net, data)
        else:
            a0, many = 0.0, 10
            for k in range(many):
                seed_all(777 + k)
                net.head = build_head(head, H, t.n_labels, t.pair, enc.config).cuda()
                v, n = auc(net, data)
                a0 += v / many
        del net
        rec = train_run(enc, H, tok, t, head, r, 777, a)
        a1, _ = auc(rec["net"], data)
        print(f"split {r} {head:5s} {n} tweets: attention AUC at the start {a0:.3f}, after fine-tuning {a1:.3f} (dev F1 {100 * rec['dev']:.2f})", flush=True)
        del rec
