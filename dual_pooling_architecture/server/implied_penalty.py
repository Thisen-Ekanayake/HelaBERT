#!/usr/bin/env python3
"""Solve the head or train it from the best constant? The penalty that a fine-tuning recipe implies for a head trained from zero (Proposition 10), in units of the mean
non-zero eigenvalue of the standardised features, for every comparison of V3 (solved) with V3zerob (trained); ablation_plan.md 8.27.

    rho = 2 kappa sqrt(B) sigma / (eta E max(n, D))      kappa = 1 (squared loss) or C (cross-entropy), sigma = rms residual of the best constant prediction

B rows per batch, peak rate eta (linear warm-up and decay), E epochs, n training rows, D inputs of the classifier. Nothing in it is fitted, and all of it is known before
the first step. rho << 1: training goes all the way down the ridge path; rho >> 1: the head is still at votes when training ends.
    python implied_penalty.py [--csv FILE]        (CPU, reads the training labels of the tasks)"""
import argparse
import csv
import math

import numpy as np

H = {"small": 384, "base": 768}


def inputs(C, pair, h):
    """[CLS] and, per stream, the mean and one attention view per class (regression: two); a pair has 2 x (tokens h + 2 relation streams of 2h) = 10h of streams."""
    return h * (1 + (10 if pair else 1) * (1 + max(C, 2)))


def rho(n, D, C, sigma, eta, epochs, B=32):
    return 2 * (C if C > 1 else 1) * math.sqrt(B) * sigma / (eta * epochs * max(n, D))


def table():
    """One dict per task, encoder and recipe whose training labels are here, sorted by rho."""
    from lab import DATA, PAPER, PAPER_HP
    rows = []
    for t in ("sts", "nhp", "sa", "old", "category", "source", "sentiment", "style"):
        try:
            train, test, _ = DATA[t]()
        except FileNotFoundError:
            print(f"# no data here for {t}")
            continue
        pair, reg, N = "text_a" in train.columns, t == "sts", len(train)
        n = N - math.ceil(0.2 * N)
        if reg:
            C, sigma = 1, float(np.std(train["labels"].astype(float)))
        else:
            p = train["labels"].value_counts(normalize=True).to_numpy()
            C, sigma = len(p), float(np.sqrt((p * (1 - p)).mean()))
        for enc, h in H.items():
            D = inputs(C, pair, h)
            recipes = [("benchmark", n, 2e-5, 5, 32)]
            if t in PAPER:                                                  # the paper's protocol: 80% of all rows, batches of 16
                (lr, ep), m = PAPER_HP["helabert_small_new" if enc == "small" else "helabert_base"][t], int(0.8 * (N + len(test)))
                recipes += [("paper, all epochs", m, lr, ep, 16), ("paper, one epoch", m, lr, 1, 16)]
            elif enc == "small":
                recipes += [(f"{m} rows, 500 steps", m, 2e-5, 500 / (m // 32), 32) for m in (250, 1000)]
            for name, m, lr, ep, B in recipes:
                rows.append(dict(task=t, encoder=enc, recipe=name, n=m, D=D, C=C, sigma=round(sigma, 3), eta=lr, epochs=round(ep, 1), rho=rho(m, D, C, sigma, lr, ep, B)))
    return sorted(rows, key=lambda r: r["rho"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = table()
    print("| task | encoder | recipe | n | D | C | sigma | eta | epochs | rho |\n|" + "---|" * 10)
    for r in rows:
        print("| " + " | ".join(f"{v:.3g}" if k in ("rho", "eta") else str(v) for k, v in r.items()) + " |")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
