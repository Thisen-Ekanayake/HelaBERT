#!/usr/bin/env python3
"""bootstrap.pooled with encoders that share no runs (ablation_plan.md 8.43): against scipy, against the old behaviour, and its error rate on made-up runs. CPU, seconds."""
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../server"))
import bootstrap as B  # noqa: E402

rng = np.random.default_rng(0)


def rows(model, runs, effect, tasks=4, sd=1.0, common=1.0):
    """made-up rows of compare(): the tasks of one run share a part of their noise"""
    base = rng.normal(0, common, len(runs))
    out = []
    for _ in range(tasks):
        d = effect + base + rng.normal(0, sd, len(runs))
        out.append({"model": model, "mean": float(d.mean()), "d_runs": dict(zip(runs, d)), "d_boot": d.mean() + rng.normal(0, 0.3, 200)})
    return out


a, b = rows("small", range(10), 1.0), rows("base", range(70, 90), 2.0, common=0.3)
r = B.pooled(a + b)
x, y = (np.array([np.mean([q["d_runs"][i] for q in part]) for i in part[0]["d_runs"]]) for part in (a, b))
want = stats.ttest_ind(x, -y, equal_var=False)                                          # mean(x) - mean(-y) = 2 x the mean of both: the same t, degrees of freedom and p
assert abs(r["p_t"] - want.pvalue) < 1e-12 and abs(r["t_mean"] - (x.mean() + y.mean()) / 2) < 1e-12 and abs(r["mean"] - r["t_mean"]) < 1e-12 and r["runs"] == 30
lo, hi = (v / 2 for v in want.confidence_interval())
assert abs(r["t_lo"] - lo) < 1e-9 and abs(r["t_hi"] - hi) < 1e-9
c = rows("base", range(10), 2.0)                                                         # the same runs for both: as before, one paired t over ten runs
r = B.pooled(a + c)
want = stats.ttest_1samp([np.mean([q["d_runs"][i] for q in a + c]) for i in range(10)], 0)
assert abs(r["p_t"] - want.pvalue) < 1e-12 and r["runs"] == 10
assert np.isnan(B.pooled(rows("small", range(1), 1.0) + rows("base", range(70, 90), 1.0))["p_t"])      # one run of an encoder: no test
wrong = np.mean([B.pooled(rows("small", range(10), 0.0) + rows("base", range(70, 90), 0.0, common=0.2))["p_t"] < 0.05 for _ in range(2000)])
assert 0.035 < wrong < 0.065, wrong
print(f"OK: pooled over encoders without shared runs equals Welch's test; false alarms at 5%: {100 * wrong:.1f}%")
