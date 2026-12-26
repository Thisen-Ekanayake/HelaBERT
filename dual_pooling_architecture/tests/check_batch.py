#!/usr/bin/env python3
"""lab.py --batch (ablation_plan.md 8.45) with made-up rows and a tiny network: how many steps, which rows, when dev is scored, and the label of the run. GPU, a few seconds."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../server"))
import lab  # noqa: E402

ROWS, TRAIN = 1006, 806                                                     # 806 rows: 25 batches of 32 and 6 rows left, 100 batches of 8 and 6 rows left


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.head = torch.nn.Embedding(ROWS, 4), torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


class Task:
    name, reg, eval_steps = "old", False, 50
    ids, y = [np.array([i]) for i in range(ROWS)], np.arange(ROWS) % 2

    def split(self, run):
        return np.arange(TRAIN), np.arange(TRAIN, ROWS)

    def score(self, y, z):
        return float((z.argmax(1) == y).mean())


used = []


def loss_of(z, y, task, n, original=lab.loss_of):
    used.append((len(y), n))
    return original(z, y, task, n)


def batcher(ids):
    seen.append([int(v[0]) for v in ids])
    return (torch.tensor([int(v[0]) for v in ids], device="cuda"),)


def new_net(*a):
    torch.manual_seed(0)
    return Tiny().cuda()


seen, lab.loss_of, lab.Batcher, lab.new_net = [], loss_of, lambda tok: batcher, new_net


def go(**more):
    used.clear(), seen.clear()
    a = SimpleNamespace(budget=10 ** 6, eval0=False, start_only=False, test=False, model_name="m", **more)
    r = lab.train_run(None, 4, None, Task(), "A", 0, 1000, a)
    train = [x for x in seen if x[0] < TRAIN]                                # the other calls are dev
    assert len(train) == r["steps"] == len(used) and all(n == m for n, m in used)               # one group per step, the loss is its mean
    return r, train, [s for s, _ in r["curve"]]


old, a32, evals32 = go()                                                    # without the option, as in all older jobs
new, b32, _ = go(batch=32)
assert old["task"] == "old" and old["curve"] == new["curve"] and a32 == b32 and old["steps"] == 125
assert all(len(x) == 32 for x in a32) and all(len({i for x in a32[25 * e:25 * e + 25] for i in x}) == 800 for e in range(5))        # like the harness: 6 rows are left out in each epoch
assert evals32 == [25, 50, 50, 75, 100, 100, 125]                           # every 50 steps and after every epoch

r, b8, evals = go(batch=8, lr=1e-6)
assert r["task"] == "old:b8:lr1e-06" and r["steps"] == 505 and [n for n, _ in used[:101]] == [8] * 100 + [6]
assert all(sorted(i for x in b8[101 * e:101 * e + 101] for i in x) == list(range(TRAIN)) for e in range(5))                        # every row once per epoch
assert evals == [101, 200, 202, 303, 400, 404, 505]                         # every 200 steps, after as many examples as 50 steps of 32
assert [i for x in a32[:25] for i in x] == [i for x in b8[:100] for i in x]                                                       # the same order of the rows
assert go(batch=16)[0]["task"] == "old:b16"
print("OK: --batch 8 takes every row once per epoch in the order of batches of 32; without it nothing changes")
