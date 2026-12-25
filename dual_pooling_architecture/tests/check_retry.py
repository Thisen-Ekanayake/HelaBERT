#!/usr/bin/env python3
"""lab.py --retry (ablation_plan.md 8.39) with made-up runs: which runs are repeated, with which seeds, what is recorded, and what happens after a kill. CPU, a few seconds."""
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../server"))
import lab  # noqa: E402

CALLS, DIES = [], []
# (task, head, run) -> (best dev, last dev) of attempt 0, 1, ...
PLAN = {("sts", "A", 0): [(0.80, 0.79)],                                                  # fine
        ("sts", "A", 1): [(0.39, 0.38), (0.78, 0.78)],                                    # below the bar, then fine
        ("sts", "A", 2): [(0.62, -0.01), (0.75, 0.10), (0.77, 0.70)],                     # collapsed after a good start, twice
        ("sts", "V3", 0): [(0.70, 0.63)],                                                 # a collapsed encoder under our head: counts, never repeated
        ("sts", "V3", 1): [(0.10, 0.1), (0.2, 0.2), (float("nan"), 0.5), (0.3, 0.3)],     # never fine: four attempts, the last counts
        ("sts", "V3", 2): [(0.40, 0.20)],                                                 # exactly on both bars: fine
        ("old", "A", 0): [(0.375, 0.375), (0.70, 0.40)],                                  # one class only, then fine (the last score does not matter here)
        ("old", "A", 1): [(0.70, 0.40)], ("old", "A", 2): [(0.70, 0.7)],
        **{("old", "V3", i): [(0.70, 0.7)] for i in range(3)}}


class Task:
    def __init__(self, name, tok, with_test=False):
        self.name, self.reg, self.y = name, name == "sts", np.array([0] * 60 + [1] * 40)

    def split(self, run):
        return np.arange(0, 100, 2), np.arange(1, 100, 2)                                 # 30 to 20: the best single class has 0.375


def run_once(encoder0, H, tok, task, head, run, seed, a):
    k = (seed - 1000 - run) // 10000
    if (task.name, head, run, k) in DIES:
        raise KeyboardInterrupt
    CALLS.append((task.name, head, run, seed))
    dev, last = PLAN[task.name, head, run][k]
    return {"model": a.model_name, "task": task.name, "head": head, "run": run, "seed": seed, "dev": dev, "last": last, "step": 1, "steps": 1, "curve": [(1, last)],
            "head_params": 1, "min": 0.0}


lab.Task, lab.train_run = Task, run_once
lab.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: None)
lab._load_encoder, lab.with_token_types = lambda path: SimpleNamespace(config=SimpleNamespace(hidden_size=8)), lambda encoder, tok: encoder
lab.R.check_framing = lambda *a: None


def go(out, *more):
    CALLS.clear()
    sys.argv = ["lab.py", "--model", "m", "--tasks", "sts,old", "--heads", "A,V3", "--runs", "0-2", "--seed", "1000", "--seed-by-run", "--out", out, *more]
    lab.main()
    return list(CALLS)


with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "a.jsonl")
    wanted = [(t, h, i, 1000 + i + 10000 * k) for t in ("sts", "old") for i in range(3) for h in ("A", "V3") for k in range(len(PLAN[t, h, i]))]
    assert go(out, "--retry", "3") == wanted
    recs = [json.loads(x) for x in open(out)]
    assert [(r["task"], r["head"], r["run"], r["seed"]) for r in recs] == wanted and all(r["attempt"] == (r["seed"] - 1000) // 10000 for r in recs)
    assert go(out, "--retry", "3") == []                                                  # started again: nothing left
    DIES[:] = [("sts", "A", 2, 1)]                                                        # killed in the second attempt of a run
    out = os.path.join(d, "b.jsonl")
    try:
        go(out, "--retry", "3")
        raise AssertionError("not killed")
    except KeyboardInterrupt:
        first = list(CALLS)
    DIES.clear()
    assert first + go(out, "--retry", "3") == wanted and sorted(map(str, recs)) == sorted(str(json.loads(x)) for x in open(out))
    out = os.path.join(d, "c.jsonl")                                                      # without --retry: one run each, no field "attempt"
    assert go(out) == [(t, h, i, 1000 + i) for t in ("sts", "old") for i in range(3) for h in ("A", "V3")] and '"attempt"' not in open(out).read()
    old, out = out, os.path.join(d, "d.jsonl")                                            # older runs without repeats in another file: only the repeats are run
    with open(old) as f:
        rows = [json.loads(x) for x in f]
    with open(old, "w") as f:
        f.writelines(json.dumps({**r, "test": 0.5}) + "\n" for r in rows if (r["task"], r["head"]) != ("old", "V3"))
    assert go(out, "--retry", "3", "--test", "--known", old) == [x for x in wanted if x[3] >= 10000 or (x[0], x[1]) == ("old", "V3")]
    assert go(out, "--retry", "3", "--test", "--known", old) == []
    with open(old, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)                                  # without test scores they do not count for a run with --test
    assert go(os.path.join(d, "e.jsonl"), "--retry", "3", "--test", "--known", old) == wanted
print("OK: --retry repeats exactly the broken runs, also after a kill")
