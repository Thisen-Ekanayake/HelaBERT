#!/usr/bin/env python3
"""lab.py --dev-out (ablation_plan.md 8.47) with made-up rows and a tiny network: training and all other results stay the same, and every row held out for dev gets the output of
the checkpoint that was best on the other half of these rows. GPU, a few seconds."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../server"))
import lab  # noqa: E402

ROWS = 1006
rng = np.random.default_rng(0)
PERM, X = rng.permutation(ROWS), rng.normal(size=(ROWS, 6))
SIGNAL = X @ rng.normal(size=6) + 2 * rng.normal(size=ROWS)                 # noisy, so that the two halves choose different checkpoints


class Tiny(torch.nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.encoder, self.head = torch.nn.Linear(6, 64), torch.nn.Linear(64, n_out)

    def forward(self, x):
        return self.head(torch.tanh(self.encoder(x)))


class Task:
    eval_steps, ids = 7, [np.array([i]) for i in range(ROWS)]

    def __init__(self, reg):
        self.reg, self.name = reg, "sts" if reg else "old"
        self.y = SIGNAL if reg else (SIGNAL > 0).astype(int)

    def split(self, run):
        return PERM[:805], PERM[805:]

    score = lab.Task.score


def batcher(ids):
    return (torch.tensor(X[[int(v[0]) for v in ids]], device="cuda", dtype=torch.float32),)


outputs, predict = [], lab.predict
lab.Batcher = lambda tok: batcher


def spy(net, ids, *a):
    z = predict(net, ids, *a)
    outputs.append(z.copy())
    return z


def go(reg, **more):
    def new_net(*a):
        torch.manual_seed(0)
        return Tiny(1 if reg else 2).cuda()
    lab.new_net, lab.predict = new_net, spy
    outputs.clear()
    a = SimpleNamespace(budget=10 ** 6, eval0=False, start_only=False, test=False, model_name="m", lr=3e-2 if reg else 3e-3, **more)
    return lab.train_run(None, 4, None, Task(reg), "A", 0, 1000, a), [z.copy() for z in outputs]


for reg in (False, True):
    old, z_old = go(reg)
    new, z_new = go(reg, dev_out=True)
    assert "dev_out" not in old and all(np.array_equal(a, b) for a, b in zip(z_old, z_new)) and len(z_old) == len(z_new) == len(new["curve"])
    assert set(new) - set(old) == {"dev_out", "dev_out_steps"} and all(old[k] == new[k] for k in old if k not in ("min", "start_gb"))        # time and memory may differ
    y, out = Task(reg).y[PERM[805:]], np.array(new["dev_out"])
    assert out.shape == (201, 1 if reg else 2)
    first, second = list(range(0, 201, 2)), list(range(1, 201, 2))            # the halves, written another way
    score = (lambda y, z: spearmanr(y, z[:, 0])[0]) if reg else (lambda y, z: f1_score(y, z.argmax(1), average="macro"))
    for k, (chosen_on, predicted) in enumerate(((first, second), (second, first))):
        s = [score(y[chosen_on], z[chosen_on]) for z in z_new]
        best = s.index(max(s))
        assert new["dev_out_steps"][k] == new["curve"][best][0]
        assert np.abs(out[predicted] - z_new[best][predicted]).max() <= 5.1e-6
    print("regression" if reg else "classes", "- best on all rows at step", new["step"], "- on the halves at", new["dev_out_steps"])
    assert len(set(new["dev_out_steps"])) == 2                                # otherwise this test says little
print("OK: --dev-out changes nothing else, and each half is predicted by the checkpoint chosen on the other half")
