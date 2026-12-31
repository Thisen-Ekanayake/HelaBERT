#!/usr/bin/env python3
"""Tables for the runs of lab.py --paper (ablation_plan.md 8.6): the paper's four tasks under the paper's own protocol.

    python paper_report.py v3/paper*.jsonl [--ref V3] [--vs A V1] [--show A P V1 F] [--epochs 1 --full A] [--tex FILE]

Primary: macro F1 (x100) of the model after the last epoch, mean +/- std over the splits, and paired differences ref - other with a
t-interval corrected for overlapping training sets (Nadeau and Bengio 2003: variance s^2 (1/k + n_test / n_train)), Holm over all
rows of a comparison; then the mean over the tasks of an encoder, taken per seed and tested in the same way. `start` is the closed-form
start before any training. Secondary: the same runs with the best epoch of the best seed, both picked by test macro F1
(looser than the paper, which picks only the seed that way and the epoch on a fifth of the training file).
--epochs N: the runs of lab.py --paper --epochs N instead (ablation_plan.md 8.12); --full A: also --ref after N epochs minus A after all.
A run that collapsed (one class for every test text) counts like every other; the comparisons it touches are shown once more without its seed (8.17)."""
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
NAMES = {"A": "standard", "P": "HF default", "V1": "dual, published", "F": "dual v2.1", "A_warm": "standard + start",
         "A@50": "standard, 50x head rate", "P@50": "HF default, 50x head rate",
         "A0": "standard, zero start", "V3clsz": "standard, zero start + intercept", "V3zero": "v3, zero start", "V3zerob": "v3, zero start + intercept", "V3": "v3", "V3cls": "standard, solved", "V3mean": "v3, mean view only", "V3att": "v3, attention view only"}


def collapsed(r):
    return len(set(r["pred"])) == 1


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
    ap.add_argument("--ref", default="V3")
    ap.add_argument("--vs", nargs="*", default=["A", "V1"])
    ap.add_argument("--show", nargs="*", default=["A", "P", "V1", "F"])
    ap.add_argument("--dry", action="store_true", help="the runs of --paper dry (training rows only)")
    ap.add_argument("--epochs", type=int, default=0, help="the runs with this many epochs instead of those of Table 4")
    ap.add_argument("--full", nargs="*", default=[], help="with --epochs: heads trained for all epochs, to compare --ref with")
    ap.add_argument("--tex")
    a = ap.parse_args()
    every = defaultdict(lambda: defaultdict(dict))                          # protocol -> (model, task) -> (head, run) -> record
    for fn in a.files:
        for r in map(json.loads, open(fn)):
            name, _, mode = r["task"].partition(":")
            if mode.startswith("paper"):
                assert abs(f1_score(r["gold"], r["pred"], average="macro") - r["last"]) < 1e-4, (fn, r["task"], r["head"], r["run"])
                every[mode][r["model"], name][r["head"], r["run"]] = r
    R, full = every["paper" + (f"-e{a.epochs}" if a.epochs else "") + ("-dry" if a.dry else "")], every["paper"]
    cells = [(m, t) for m in MODELS for t in TASKS if (m, t) in R]
    heads = [h for h in dict.fromkeys([*a.show, *a.vs]) if any((h, i) in R[c] for c in cells for i in range(5))] + [a.ref]
    name = lambda h: NAMES.get(h, h)                                                                        # noqa: E731
    runs = lambda c, h: [i for i in range(5) if (h, i) in R[c]]                                              # noqa: E731
    last = lambda c, h: [100 * R[c][h, i]["last"] for i in runs(c, h)]                                       # noqa: E731
    print("| encoder | task | " + " | ".join(map(name, heads)) + f" | {name(a.ref)}, start alone |\n|---|---|" + "---|" * (len(heads) + 1))
    tex = []
    for c in cells:
        v = {h: last(c, h) for h in heads}
        top = max(np.mean(x) for x in v.values() if x)
        show = ["-" if not x else f"{'**' if np.mean(x) == top else ''}{np.mean(x):.2f}{'**' if np.mean(x) == top else ''} ± {np.std(x):.2f}"
                + ("" if len(x) == 5 else f" ({len(x)})") for x in v.values()]
        st = [100 * R[c][a.ref, i]["curve"][0][1] for i in runs(c, a.ref) if R[c][a.ref, i]["curve"][0][0] == 0]
        print(f"| {MODELS[c[0]]} | {TASKS[c[1]]} | " + " | ".join(show) + (f" | {np.mean(st):.2f} |" if st else " | - |"))
        tex.append((c, v, top))
    dead = {c: {h: x for h in heads if (x := [R[c][h, i]["seed"] for i in runs(c, h) if collapsed(R[c][h, i])])} for c in cells}
    if any(dead.values()):
        print("\nCollapsed runs (one class for every test text): " + "; ".join(f"{MODELS[c[0]]}, {TASKS[c[1]]}: " + ", ".join(
            f"{name(h)} {len(x)} of {len(runs(c, h))} (seed {', '.join(map(str, x))})" for h, x in dead[c].items()) for c in cells if dead[c]) + ".")
    diff = {}

    def compare(h, other, title):
        rows, bad = [], {}
        for c in cells:
            d = {i: 100 * (R[c][a.ref, i]["last"] - other[c][h, i]["last"]) for i in runs(c, a.ref) if (h, i) in other.get(c, {})}
            if d:
                r = R[c][a.ref, min(d)]
                rows.append((c, d, corrected_t(list(d.values()), r["n_test"] / r["n_train"]), r["n_test"] / r["n_train"]))
                bad[c] = {i: R[c][a.ref, i]["seed"] for i in d if collapsed(R[c][a.ref, i]) or collapsed(other[c][h, i])}
        if not rows:
            return
        print(f"\n| {title} | mean | 95% interval (corrected) | wins | p | Holm p |\n|---|---|---|---|---|---|")
        for (c, d, (m, lo, hi, p), _), q in zip(rows, holm([x[2][3] for x in rows])):
            if other is R:
                diff[c, h] = (m, q)
            print(f"| {MODELS[c[0]]}, {TASKS[c[1]]} | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in d.values())}/{len(d)} | {fmt_p(p)} | {fmt_p(q)} |")
        for some in ([[x for x in rows if x[0][0] == m] for m in MODELS] + ([rows] if len({x[0][0] for x in rows}) > 1 else [])):
            seeds = sorted(set.intersection(*(set(x[1]) for x in some))) if some else []
            if len(some) > 1 and len(seeds) > 1:                            # one value per seed: its mean over the tasks
                v = [float(np.mean([x[1][i] for x in some])) for i in seeds]
                m, lo, hi, p = corrected_t(v, float(np.mean([x[3] for x in some])))
                who = MODELS[some[0][0][0]] if len({x[0][0] for x in some}) == 1 else "both encoders"
                print(f"| **{who}, mean of {len(some)}** | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in v)}/{len(v)} | {fmt_p(p)} | - |")
        for m in MODELS:                                                    # after the fact (8.17): the same without the seeds of collapsed runs
            some, out = [x for x in rows if x[0][0] == m], {i: s for c in bad if c[0] == m for i, s in bad[c].items()}
            if out:
                note = "without seed " + ", ".join(str(out[i]) for i in sorted(out))
                seeds = [i for i in sorted(set.intersection(*(set(x[1]) for x in some))) if i not in out]
                lines = [(f"{MODELS[m]}, {TASKS[c[1]]}, {note}", [x for i, x in d.items() if i not in bad[c]], ratio) for c, d, _, ratio in some if bad[c]]
                if len(some) > 1:
                    lines.append((f"{MODELS[m]}, mean of {len(some)}, {note}", [float(np.mean([x[1][i] for x in some])) for i in seeds], float(np.mean([x[3] for x in some]))))
                for what, v, ratio in lines:
                    mean, lo, hi, p = corrected_t(v, ratio) if v else [float("nan")] * 4
                    print(f"| *{what}* | {mean:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sum(x > 0 for x in v)}/{len(v)} | {fmt_p(p)} | - |")
    for h in a.vs:
        compare(h, R, f"{name(a.ref)} − {name(h)}")
    for h in a.full:
        compare(h, full, f"{name(a.ref)} after {a.epochs} epoch{'s' * (a.epochs > 1)} − {name(h)} after all")
    print("\nWith the best epoch of the best seed, both picked by test score (looser than the paper's rule; not evidence):\n")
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
