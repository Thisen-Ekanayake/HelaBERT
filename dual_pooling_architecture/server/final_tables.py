#!/usr/bin/env python3
"""The final tables of dual pooling v3 (ablation_plan.md, section 8), written from the result files, so no number is copied by hand.

    python final_tables.py outputs/T1 outputs/T2 outputs/T3 outputs/V3 [--ref head_V3] [--base head_A]
                           [--show head_A head_P head_B head_F] [--models ...] [--tasks ...] [--first 5] [--reps 10000] [--tex FILE]

One row per encoder and task: mean +/- std over the runs of every head in --show and of --ref, the paired difference ref - base with
its 95% t-interval, and Holm-adjusted p-values (paired t over the runs; paired bootstrap over the test rows, bootstrap.py) over the
rows of the table. Then, for --base and for every other head: the difference per row, and its mean over all rows, and without STS, with a
paired t over the run indices and a bootstrap over the test rows that all encoders share (ablation_plan.md 8.5); if the rows have
different numbers of runs, also a test over every run (8.22). For the ablations:
--show head_V3cls head_V3mean ... --models helabert_small_new. --tex also writes the first table as LaTeX."""
import argparse
import math

import numpy as np

import bootstrap
from summarize import runs_by_index

MODELS = {"helabert_small_new": "HelaBERT-small", "helabert_base": "HelaBERT-base", "sinbert_small": "SinBERT-small",
          "sinbert_large": "SinBERT-large", "si_roberta_mc4": "Sinhala-RoBERTa", "xlm_roberta_base": "XLM-R-base", "infoxlm_large": "info-XLM-Large"}
TASKS = {"sa": "SA", "old": "OLD", "nhp": "NHP", "sts": "STS"}
NAMES = {"head_A": "standard", "head_P": "HF default", "head_B": "[CLS]-MLP", "head_F": "dual v2.1", "head_V1": "dual, published", "head_V3": "v3",
         "head_V3cls": "standard + closed-form start", "head_V3cold": "v3, random start", "head_V3mean": "v3, mean views only",
         "head_V3att": "v3, attention views only", "head_V3zero": "v3, zero start", "head_V3zerob": "v3, zero start + intercept", "head_A0": "standard, zero start", "head_V3clsz": "standard, zero start + intercept",
         "head_V3rand": "v3, random queries", "head_V3norel": "v3, no relations", "head_V3deep": "v3, three depths",
         "head_V3seen": "v3, queries see the label", "head_V3train": "v3, trained head",
         "head_A_hlr1e-3": "standard, 50x head rate", "head_P_hlr1e-3": "HF default, 50x head rate",
         "head_P+z": "HF default, zero start + intercept", "head_V1+z": "dual, published, zero start + intercept", "head_F+z": "dual v2.1, zero start + intercept"}


def star(p):
    return "" if math.isnan(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ref", default="head_V3")
    ap.add_argument("--base", default="head_A")
    ap.add_argument("--show", nargs="*", default=["head_A", "head_P", "head_B", "head_F"])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--first", type=int, default=0, help="only the first N runs of every head, when some have more than others")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--tex")
    a = ap.parse_args()
    res = bootstrap.read(a.folders, a.first)
    others = [h for h in dict.fromkeys([a.base, *a.show]) if h != a.ref]
    rows = bootstrap.compare(argparse.Namespace(folders=a.folders, ref=a.ref, vs=others, reps=a.reps, seed=0, chunk=250,
                                                models=a.models, tasks=a.tasks, first=a.first, shared=True))
    by = {(r["model"], r["task"], r["other"]): r for r in rows}

    def score(m, t, h):
        v = list(runs_by_index(res[(m, t)][h][0]).values()) if h in res.get((m, t), {}) else []
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else None
    cells = [(m, t) for m in a.models for t in a.tasks if (m, t, a.base) in by]
    heads = [h for h in a.show if h != a.ref] + [a.ref]
    name = lambda h: NAMES.get(h, h.replace("head_", ""))                                                    # noqa: E731
    print(f"Test scores x100 (macro F1; STS Spearman), mean ± std over the runs; difference {name(a.ref)} − {name(a.base)} "
          f"paired by run; Holm over the {len(cells)} rows.\n")
    print("| encoder | task | " + " | ".join(map(name, heads)) + " | difference | 95% t-interval | wins | Holm p (t) | Holm p (boot) |")
    print("|---|---|" + "---|" * (len(heads) + 5))
    tex, last = [], None
    for m, t in cells:
        r, s = by[(m, t, a.base)], {h: score(m, t, h) for h in heads}
        top = max(v[0] for v in s.values() if v)
        x, y = (runs_by_index(res[(m, t)][h][0]) for h in (a.ref, a.base))
        wins = f"{sum(x[i] > y[i] for i in x if i in y)}/{r['runs']}"
        show = [("-" if v is None else f"{'**' if v[0] == top else ''}{v[0]:.2f}{'**' if v[0] == top else ''} ± {v[1]:.2f}") for v in s.values()]
        print(f"| {MODELS.get(m, m)} | {TASKS[t]} | " + " | ".join(show) + f" | {r['mean']:+.2f} | [{r['t_lo']:+.2f}, {r['t_hi']:+.2f}] | "
              f"{wins} | {bootstrap.fmt_p(r['p_t_holm'])} | {bootstrap.fmt_p(r['p_b_holm'])} |")
        first = MODELS.get(m, m) if m != last else ""
        if last is not None and m != last:
            tex.append(r"\midrule")
        last = m
        tex.append(" & ".join([first, TASKS[t]] + [("--" if v is None else (rf"\textbf{{{v[0]:.2f}}}" if v[0] == top else f"{v[0]:.2f}"))
                                                  for v in s.values()]
                              + [rf"${r['mean']:+.2f}${star(max(r['p_t_holm'], r['p_b_holm']))}"]) + r" \\")

    counts = {name(h): sorted({v[2] for m, t in cells for v in [score(m, t, h)] if v}) for h in heads}
    print("\nRuns per cell: " + ", ".join(f"{h} {'/'.join(map(str, n))}" for h, n in counts.items()) + ".")

    def pooled(other):
        for label, some in (("all rows", cells), ("without STS", [c for c in cells if c[1] != "sts"])):
            rs = [by[c + (other,)] for c in some if c + (other,) in by]
            if rs and min(r["runs"] for r in rs) > 1:
                x = bootstrap.pooled(rs)
                print(f"Pooled, {label} ({len(rs)}): {x['mean']:+.2f}; over {x['runs']} run indices {x['t_mean']:+.2f} [{x['t_lo']:+.2f}, "
                      f"{x['t_hi']:+.2f}], p (t) {bootstrap.fmt_p(x['p_t'])}"
                      + (f"; every run [{x['a_lo']:+.2f}, {x['a_hi']:+.2f}], p {bootstrap.fmt_p(x['p_all'])}" if x["p_all"] != x["p_t"] else "") + f"; test rows [{x['b_lo']:+.2f}, {x['b_hi']:+.2f}], p (boot) "
                      f"{bootstrap.fmt_p(x['p_b'])}")
    print()
    pooled(a.base)
    d = [by[c + (a.base,)]["mean"] for c in cells]
    print(f"\nMean difference over the {len(cells)} rows: {np.mean(d):+.2f}; positive in {sum(x > 0 for x in d)}; Holm p < 0.05 in both tests: "
          f"{sum(max(by[c + (a.base,)]['p_t_holm'], by[c + (a.base,)]['p_b_holm']) < .05 and x > 0 for c, x in zip(cells, d))} better, "
          f"{sum(max(by[c + (a.base,)]['p_t_holm'], by[c + (a.base,)]['p_b_holm']) < .05 and x < 0 for c, x in zip(cells, d))} worse.")
    for h in others:
        if h != a.base and any(c + (h,) in by for c in cells):
            print(f"\n{name(a.ref)} − {name(h)}: " + "; ".join(
                f"{MODELS.get(m, m)} {TASKS[t]} {by[m, t, h]['mean']:+.2f} (t {bootstrap.fmt_p(by[m, t, h]['p_t_holm'])}, "
                f"boot {bootstrap.fmt_p(by[m, t, h]['p_b_holm'])})" for m, t in cells if (m, t, h) in by))
            pooled(h)
    if a.tex:
        with open(a.tex, "w") as f:
            f.write("\\begin{tabular}{ll" + "r" * (len(heads) + 1) + "}\n\\toprule\nEncoder & Task & "
                    + " & ".join(name(h).replace("[CLS]", "\\texttt{[CLS]}") for h in heads) + r" & $\Delta$ \\" + "\n\\midrule\n"
                    + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
