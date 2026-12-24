#!/usr/bin/env python3
"""The claims about dual pooling v3 that were written down before its first test score (ablation_plan.md 8.11, D1-D9), and four later ones, each written before its test runs (V3att: 8.16; D10: 8.19; D10b: 8.20; D11: 8.23, with v2.1 on base: 8.25), from the result files.

    python claims.py outputs/M outputs/V3 outputs/T1 outputs/T2 outputs/T3 [--models helabert_small_new helabert_base] [--ref head_V3]
                     [--reps 10000]

One row per comparison and encoder: the paired difference ref - other in test score x100 on every task (** if p < 0.05 in both the paired t over the runs
and the paired bootstrap over the test rows, Holm over all encoder x task cells of the comparison), then the mean over the tasks, with and without STS, with both
p-values of the pooled test (8.5); two values under p (t): over the run indices that all tasks share / over every run (8.22). Two heads are compared on the runs both have. The last row of a comparison pools all encoders."""
import argparse

import bootstrap
from final_tables import MODELS, NAMES, TASKS

CLAIMS = [("D1", "beats the standard head", ["head_A"]),
          ("8.18", "beats the published head", ["head_V1"]),
          ("D2", "beats the other heads, each at its better learning rate", ["head_P", "head_B", "head_F", "head_A_hlr1e-3", "head_P_hlr1e-3"]),
          ("D3", "not only a solved head", ["head_V3cls"]),
          ("D4", "not only the architecture", ["head_V3cold"]),
          ("D5", "both views count", ["head_V3mean", "head_V3att", "head_V3rand"]),
          ("D6", "relations need token-level comparison", ["head_V3norel"]),
          ("D7", "more depths do not help", ["head_V3deep"]),
          ("D8", "queries must not know the row's label", ["head_V3seen"]),
          ("D9", "the solved head should not be trained further", ["head_V3train"]),
          ("D10", "solving counts, not only a start that is not random", ["head_V3zero"]),
          ("D10b", "the same against a zero start with its intercept", ["head_V3zerob"]),
          ("D11", "beats other heads that start in the best simple way", ["head_V3clsz", "head_F+z"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ref", default="head_V3")
    ap.add_argument("--models", nargs="*", default=["helabert_small_new", "helabert_base"])
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    vs = [h for _, _, heads in CLAIMS for h in heads]
    rows = bootstrap.compare(argparse.Namespace(folders=a.folders, ref=a.ref, vs=vs, reps=a.reps, seed=0, chunk=250, models=a.models,
                                                tasks=list(TASKS), first=a.first, shared=True))
    by = {(r["model"], r["task"], r["other"]): r for r in rows}
    p = bootstrap.fmt_p
    print("| claim | " + NAMES.get(a.ref, a.ref) + " minus | encoder | runs | " + " | ".join(TASKS.values())
          + " | mean | p (t) | p (boot) | without STS | p (t) | p (boot) |")
    print("|---" * (10 + len(TASKS)) + "|")

    def tail(rs):
        out = []
        for some in (rs, [r for r in rs if r["task"] != "sts"]):
            x = bootstrap.pooled(some) if some and min(r["runs"] for r in some) > 1 else None
            out += [f"{x['mean']:+.2f}", p(x["p_t"]) + (f" / {p(x['p_all'])}" if x["p_all"] != x["p_t"] else ""), p(x["p_b"])] if x else ["-"] * 3
        return " | ".join(out)

    for number, text, heads in CLAIMS:
        for h in heads:
            every = [r for r in rows if r["other"] == h]
            for m in a.models:
                rs = [r for r in every if r["model"] == m]
                if not rs:
                    continue
                cell = []
                for t in TASKS:
                    r = by.get((m, t, h))
                    sure = r and max(r["p_t_holm"], r["p_b_holm"]) < .05
                    cell.append("-" if r is None else f"{'**' if sure else ''}{r['mean']:+.2f}{'**' if sure else ''}")
                print(f"| {number} {text} | {NAMES.get(h, h)} | {MODELS[m]} | {'/'.join(map(str, sorted({r['runs'] for r in rs})))} | "
                      + " | ".join(cell) + f" | {tail(rs)} |")
            if len({r["model"] for r in every}) > 1:
                print(f"| {number} | {NAMES.get(h, h)} | all ({len(every)} cells) | {'/'.join(map(str, sorted({r['runs'] for r in every})))} | "
                      + " | ".join("" for _ in TASKS) + f" | {tail(every)} |")


if __name__ == "__main__":
    main()
