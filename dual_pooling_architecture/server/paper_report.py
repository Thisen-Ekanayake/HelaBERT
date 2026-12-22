#!/usr/bin/env python3
"""Tables for the runs of lab.py --paper (ablation_plan.md 8.6): the paper's four tasks under the paper's own protocol.

    python paper_report.py v3/paper*.jsonl [--ref L_auto] [--vs A V1] [--show A P V1 F] [--tex FILE]

Primary: macro F1 (x100) of the model after the last epoch, mean +/- std over the splits, and paired differences ref - other with a
t-interval corrected for overlapping training sets (Nadeau and Bengio 2003: variance s^2 (1/k + n_test / n_train)), Holm over all
rows of a comparison. `start` is the closed-form start before any training. Secondary: the same runs under the paper's reporting
rule, the best epoch of the best seed by test macro F1."""
import argparse
import json
import math
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

from bootstrap import fmt_p, holm

TASKS = {"category": "News category", "source": "News source", "sentiment": "Sentiment", "style": "Writing style"}
MODELS = {"helabert_small_new": "HelaBERT-small", "helabert_base": "HelaBERT-base"}
NAMES = {"A": "standard", "P": "HF default", "V1": "dual, published", "F": "dual v2.1", "A_warm": "standard + start"}


def corrected_t(d, ratio):
    k, m, s = len(d), float(np.mean(d)), float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")
    se = s * math.sqrt(1 / k + ratio)
    if not se > 0:
        return m, float("nan"), float("nan"), float("nan")
    half = stats.t.ppf(.975, k - 1) * se
    return m, m - half, m + half, float(2 * stats.t.sf(abs(m) / se, k - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default="L_auto")
    ap.add_argument("--vs", nargs="*", default=["A", "V1"])
    ap.add_argument("--show", nargs="*", default=["A", "P", "V1", "F"])
    ap.add_argument("--dry", action="store_true", help="the runs of --paper dry (training rows only)")
    ap.add_argument("--tex")
    a = ap.parse_args()
    R = defaultdict(dict)                                                   # (model, task) -> (head, run) -> record
    for fn in a.files:
        for r in map(json.loads, open(fn)):
            name, _, mode = r["task"].partition(":")
            if mode == ("paper-dry" if a.dry else "paper"):
                assert abs(f1_score(r["gold"], r["pred"], average="macro") - r["last"]) < 1e-4, (fn, r["task"], r["head"], r["run"])
                R[r["model"], name][r["head"], r["run"]] = r
    cells = [(m, t) for m in MODELS for t in TASKS if (m, t) in R]
    heads = [h for h in dict.fromkeys([*a.show, *a.vs]) if any((h, i) in R[c] for c in cells for i in range(5))] + [a.ref]
    name = lambda h: "v3" if h == a.ref else NAMES.get(h, h)                                                 # noqa: E731
    runs = lambda c, h: [i for i in range(5) if (h, i) in R[c]]                                              # noqa: E731
    last = lambda c, h: [100 * R[c][h, i]["last"] for i in runs(c, h)]                                       # noqa: E731
    print("| encoder | task | " + " | ".join(map(name, heads)) + " | v3, start alone |\n|---|---|" + "---|" * (len(heads) + 1))
    tex = []
    for c in cells:
        v = {h: last(c, h) for h in heads}
        top = max(np.mean(x) for x in v.values() if x)
        show = ["-" if not x else f"{'**' if np.mean(x) == top else ''}{np.mean(x):.2f}{'**' if np.mean(x) == top else ''} ± {np.std(x):.2f}"
                + ("" if len(x) == 5 else f" ({len(x)})") for x in v.values()]
        st = [100 * R[c][a.ref, i]["curve"][0][1] for i in runs(c, a.ref) if R[c][a.ref, i]["curve"][0][0] == 0]
        print(f"| {MODELS[c[0]]} | {TASKS[c[1]]} | " + " | ".join(show) + f" | {np.mean(st):.2f} |" if st else " | - |")
        tex.append((c, v, top))
    diff = {}
    for h in a.vs:
        rows = []
        for c in cells:
            both = [i for i in runs(c, a.ref) if (h, i) in R[c]]
            if both:
                d = [100 * (R[c][a.ref, i]["last"] - R[c][h, i]["last"]) for i in both]
                r = R[c][a.ref, both[0]]
                rows.append((c, d, corrected_t(d, r["n_test"] / r["n_train"])))
        if not rows:
            continue
        print(f"\n| v3 − {name(h)} | mean | 95% interval (corrected) | wins | p | Holm p |\n|---|---|---|---|---|---|")
        for (c, d, (m, lo, hi, p)), q in zip(rows, holm([x[2][3] for x in rows])):
            diff[c, h] = (m, q)
            print(f"| {MODELS[c[0]]}, {TASKS[c[1]]} | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in d)}/{len(d)} | {fmt_p(p)} | {fmt_p(q)} |")
        print(f"mean over the {len(rows)} rows: {np.mean([x[2][0] for x in rows]):+.2f}")
    print("\nUnder the paper's rule (best epoch of the best seed, chosen by test score; not evidence):\n")
    print("| encoder | task | " + " | ".join(map(name, heads)) + " |\n|---|---|" + "---|" * len(heads))
    for c in cells:
        best = {h: max((100 * v for i in runs(c, h) for s, v in R[c][h, i]["curve"] if s), default=None) for h in heads}
        print(f"| {MODELS[c[0]]} | {TASKS[c[1]]} | " + " | ".join("-" if v is None else f"{v:.2f}" for v in best.values()) + " |")
    if a.tex:
        star = lambda q: "" if math.isnan(q) else "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else ""       # noqa: E731
        with open(a.tex, "w") as f:
            f.write("\\begin{tabular}{ll" + "r" * (len(heads) + len(a.vs)) + "}\n\\toprule\nEncoder & Task & " + " & ".join(map(name, heads))
                    + "".join(f" & $\\Delta$ {name(h)}" for h in a.vs) + " \\\\\n\\midrule\n")
            prev = None
            for c, v, top in tex:
                f.write(("\\midrule\n" if prev and c[0] != prev else "") + " & ".join(
                    [MODELS[c[0]] if c[0] != prev else "", TASKS[c[1]]] + ["--" if not x else (rf"\textbf{{{np.mean(x):.2f}}}" if np.mean(x) == top
                                                                                              else f"{np.mean(x):.2f}") for x in v.values()]
                    + [rf"${diff[c, h][0]:+.2f}${star(diff[c, h][1])}" if (c, h) in diff else "--" for h in a.vs]) + " \\\\\n")
                prev = c[0]
            f.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
