#!/usr/bin/env python3
"""The LaTeX tables of the paper section on dual pooling v3 (dual_pooling_v3.tex), from the result files.

    python paper_tables.py --out results_v3/tex [--reps 10000]          in the main folder of the server (outputs/, v3/); PYTHONPATH=.

main.tex      Sinhala-GLUE, ten runs: standard, default and v3 head on both encoders, with the mean over the tasks
heads.tex     the other heads: v3 minus each of them, mean over the tasks
parts.tex     ablations: what is lost when a part of v3 is taken out
paper.tex     the four tasks of the paper after one epoch and after all epochs
few.tex       250 and 1,000 training rows
seeds.tex     another random start in every run: v3 minus each head; HelaBERT-base from the 20 runs of plan 8.39
start.tex     how the head starts x what it reads, with the same runs, both encoders side by side
again.tex     the second experiment on HelaBERT-base, 40 runs: our head, trained and solved, against the well-started standard head (plan 8.47)
encoders.tex  six heads on the other encoders (plan 8.40, 8.41; broken runs repeated), with the number of runs that broke at the first attempt
encoder_parts.tex  the parts of v3 there
settings.tex  the usual heads and ours with the settings that the benchmark's authors used for their public models, batches of 8 at 1e-5 (plan 8.45, 8.46)
A star: p < 0.05 in all planned tests (ablation_plan.md, section 8): for a cell, paired t over the runs and bootstrap over the test rows, each after Holm over the
table; for a mean, the same two tests of the mean (8.5) and, if the tasks have different numbers of runs, a third one over all of them (8.22); for the paper's tasks the corrected t (8.6). What has no runs yet is left out.
A dagger: one of the runs behind this score collapsed (one class for every test text; 8.17)."""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

import bootstrap
from summarize import runs_by_index

MODELS = {"helabert_small_new": "HelaBERT-small", "helabert_base": "HelaBERT-base"}
OTHERS = {"sinbert_small": "SinBERT-small", "sinbert_large": "SinBERT-large", "si_roberta_mc4": "Sinhala-RoBERTa", "xlm_roberta_base": "XLM-R-base",
          "infoxlm_large": "info-XLM-Large"}
TASKS = {"sa": "SA", "old": "OLD", "nhp": "NHP", "sts": "STS"}
PAPER = {"category": "News category", "source": "News source", "sentiment": "Sentiment", "style": "Writing style"}
FOLDERS = ["outputs/M", "outputs/V3", "outputs/T1", "outputs/T2", "outputs/T3"]
LAB, LAB_ALL = ["outputs/S3"], ["outputs/S"]            # lab trainer, another random start in every run (ablation_plan.md 8.22, 8.24); S3: without the runs of the larger encoders that collapsed at any time
                                                        # (8.26, third view: where the views differ, the least favourable one for our head)
OWN, ENC = ["outputs/SB"], ["outputs/SE"]               # own starts: HelaBERT-small (runs 0-9) with the 20 new runs on base (8.39, 8.42), and the other encoders (8.40, 8.41); a broken run is replaced by its repeat
AGAIN = ["outputs/S40"]                                 # the second experiment on HelaBERT-base (8.47): 40 further runs of the [CLS] head and of all views, both trained from the best constant, and of our solved head
SET8 = ["outputs/S8"]                                   # batches of 8 at 1e-5: the same encoders as in OWN, and SinBERT-small
HEADS = [("head_A", "Standard"), ("head_V3clsz", "Standard, best constant"), ("head_A_hlr1e-3", "Standard, faster head"), ("head_P", "Default"), ("head_P_hlr1e-3", "Default, faster head"),
         ("head_B", r"\texttt{[CLS]} + hidden layer"), ("head_F", "Dual pooling, trained")]
SEEDS = [("head_A", "Standard"), ("head_P", "Default"), ("head_V1", "Published dual"), ("head_V3clsz", "Standard, best const."),
         ("head_F+z", "Earlier dual, best const."), ("head_V3zerob", "Ours, best const.")]
ENC_HEADS = [("head_A", "Standard"), ("head_P", "Default"), ("head_V1", "Published dual"), ("head_V3clsz", "Standard, best const."), ("head_V3zerob", "Ours, best const."), ("head_V3", "Ours")]
STARTS = [("random start", "head_A", "head_V3cold"), ("best constant", "head_V3clsz", "head_V3zerob"), ("solved", "head_V3cls", "head_V3")]
PARTS = [("head_V3mean", "mean view only"), ("head_V3att", "attention view only"), ("head_V3rand", "random queries"),
         ("head_V3norel", "no token relations (pairs)"),
         ("head_V3cls", r"\texttt{[CLS]} only"), ("head_V3seen", "queries not honest"), ("head_V3train", "head trained further"),
         ("head_V3cold", "random start, trained"), ("head_V3zerob", "best constant, trained"), ("head_V3deep", "tokens of three depths")]
SHORT = {"head_V3mean": ("mean", "view only"), "head_V3att": ("attention", "view only"), "head_V3rand": ("random", "queries"), "head_V3norel": ("no token", "relations"), "head_V3cls": (r"\texttt{[CLS]}", "only"),
         "head_V3seen": ("queries", "not honest"), "head_V3train": ("trained", "further"), "head_V3cold": ("random", "start"), "head_V3zerob": ("best", "constant"), "head_V3deep": ("three", "depths")}      # the same parts as column heads


def signed(x, sure=False, bold=False):
    s = f"{x:+.2f}".replace("+", "{+}").replace("-", "{-}")
    return "$" + (rf"\mathbf{{{s}}}" if bold else s) + ("^{*}" if sure else "") + "$"


def scores(values):
    """Scores of one row as LaTeX, the best in bold."""
    top = max(round(v, 2) for v in values if v is not None)
    return ["--" if v is None else rf"\textbf{{{v:.2f}}}" if round(v, 2) == top else f"{v:.2f}" for v in values]


def sure(r):
    return max(r["p_t_holm"], r["p_b_holm"]) < .05


def pool(rows):
    """(mean, significant in all tests) over some rows of one comparison."""
    x = bootstrap.pooled(rows)
    return x["mean"], max(x["p_t"], x["p_all"], x["p_b"]) < .05


def compare(folders, ref, others, reps, first=0, models=MODELS):
    """All comparisons with at least five runs, so a job that is still running shows nothing instead of a half-finished number. In the lab's folder, where collapsed runs are
    missing, both heads must have five runs in all and share three."""
    rows = bootstrap.compare(argparse.Namespace(folders=folders, ref=ref, vs=others, reps=reps, seed=0, chunk=250, models=list(models),
                                                tasks=list(TASKS), first=first, shared=True))
    if folders != LAB:
        return [r for r in rows if r["runs"] >= 5]
    res = bootstrap.read(LAB_ALL, 0)
    done = lambda r: len(set.intersection(*(set(runs_by_index(res[r["model"], r["task"]][h][0])) for h in (ref, r["other"])))) >= 5      # noqa: E731
    return [r for r in rows if r["runs"] >= 3 and done(r)]


def table(path, spec, head, body):
    """head: the line above the first rule; None if body brings its own"""
    top = f"{head} \\\\\n\\midrule\n" if head else ""
    with open(path, "w") as f:
        f.write(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{top}" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
    print(f"\n% {path}\n" + open(path).read(), end="")


def rows_of(cells):
    return " & ".join(cells) + r" \\"


def heading(body, text, columns):
    """A group of rows with a heading of its own; saves a column that would repeat it."""
    body += ([r"\midrule"] if body else []) + [rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{text}}}}} \\"]


def main_table(a, name="main.tex", models=MODELS, folders=FOLDERS, every=None):
    """every: folder with all runs; where folders leaves out failed ones of these heads, the mean over all runs is added below the other"""
    rows, res = compare(folders, "head_V3", ["head_A", "head_P"], a.reps, models=models), bootstrap.read(folders, 0)
    by, body = {(r["model"], r["task"], r["other"]): r for r in rows}, []
    for m in models:
        have = [t for t in TASKS if (m, t, "head_A") in by and (m, t, "head_P") in by]
        if not have:
            continue
        heading(body, models[m], 6)

        def mean(t, h):
            """Over the runs of this head; in the lab's folder failed runs are missing, and a difference is over the runs that both heads have."""
            return float(np.mean(list(runs_by_index(res[m, t][h][0]).values())))                              # noqa: B023
        for t in have:
            body.append(rows_of([TASKS[t], *scores([mean(t, h) for h in ("head_A", "head_P", "head_V3")]),
                                 *(signed(by[m, t, h]["mean"], sure(by[m, t, h])) for h in ("head_A", "head_P"))]))
        body.append(rows_of(["mean" if len(have) == len(TASKS) else f"mean ({len(have)})", *scores([float(np.mean([mean(t, h) for t in have])) for h in ("head_A", "head_P", "head_V3")]),
                             *(signed(*pool([by[m, t, h] for t in have])) for h in ("head_A", "head_P"))]))
        if every:
            full = bootstrap.read(every, 0); n = lambda r, t, h: len(runs_by_index(r[m, t][h][0]))              # noqa: E702, E731
            if any(n(full, t, h) > n(res, t, h) for t in have for h in ("head_A", "head_P", "head_V3")):
                al = {(r["task"], r["other"]): r for r in compare(every, "head_V3", ["head_A", "head_P"], a.reps, models={m: models[m]})}
                every_mean = lambda h: float(np.mean([np.mean(list(runs_by_index(full[m, t][h][0]).values())) for t in have]))      # noqa: E731
                body.append(rows_of(["mean, all runs", *scores([every_mean(h) for h in ("head_A", "head_P", "head_V3")]), *(signed(*pool([al[t, h] for t in have])) for h in ("head_A", "head_P"))]))
    if body or models is MODELS:
        table(os.path.join(a.out, name), "@{}lrrrrr@{}", r"Task & Std. & Def. & Ours & $\Delta$ Std. & $\Delta$ Def.", body)


def merged(others, reps, first):
    """Comparisons with our head from both trainers. For an encoder and a head they come from the first source that has the most tasks for them: the harness, the runs with own starts
    (the 20 new ones on base, 8.39), the older ones; a difference never mixes two of them. Holm's correction is done again over all rows of a comparison. The lab's runs all count
    (first applies to the harness): on base STS, runs 5-9 were added because the first five misled (8.22)."""
    sources = [compare(f, "head_V3", others, reps, first if f is FOLDERS else 0) for f in (FOLDERS, OWN, LAB) if os.path.isdir(f[0])]
    rows = lambda s, m, h: [r for r in s if (r["model"], r["other"]) == (m, h)]                              # noqa: E731
    parts = [r for m in MODELS for h in others for r in max((rows(s, m, h) for s in sources), key=len)]      # max: the first of the longest
    for h in others:
        some = [r for r in parts if r["other"] == h]
        for key in ("p_t", "p_b"):
            for r, p in zip(some, bootstrap.holm([r[key] for r in some])):
                r[key + "_holm"] = p
    return parts


def own_starts(others, reps):
    """Another random start in every run; before the 20 new runs on base are there, the older ones."""
    return compare(OWN if os.path.isdir(OWN[0]) else LAB, "head_V3", others, reps)


def difference_table(a, name, variants, first, sign, lab_only=False):
    """One line per variant: for each encoder the difference on every task and its mean (with the number of tasks if not all are there). For a table over two columns."""
    others, body = [h for h, _ in variants], []
    if lab_only and not os.path.isdir(LAB[0]):
        return
    rows = own_starts(others, a.reps) if lab_only else merged(others, a.reps, first)
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    for h, label in variants:
        line = [label]
        for m in models:
            have = {r["task"]: r for r in rows if r["model"] == m and r["other"] == h}
            line += [signed(sign * have[t]["mean"], sure(have[t])) if t in have else "--" for t in TASKS]
            if have:
                v, s = pool(list(have.values()))
                full = {"sa", "nhp", "sts"} if h == "head_V3norel" else set(TASKS)
                line.append(signed(sign * v, s) + ("" if set(have) == full else rf"~({len(have)})"))
            else:
                line.append("--")
        if set(line[1:]) != {"--"}:
            body.append(rows_of(line))
    if body:
        lines = [(2 + 5 * i, 6 + 5 * i) for i in range(len(models))]
        table(os.path.join(a.out, name), "@{}l" + "rrrrr" * len(models) + "@{}",
              "".join(rf" & \multicolumn{{5}}{{c}}{{{MODELS[m]}}}" for m in models) + r" \\" + "\n" + "".join(rf"\cmidrule(lr){{{i}-{j}}}" for i, j in lines) + "\n"
              + " & ".join(["", *[*TASKS.values(), "mean"] * len(models)]), body)


def start_cells(a, m, folders, first, least):
    """{start: the cells of [CLS] alone, of all views, and of their difference}, over the runs that both heads have"""
    res, cells = bootstrap.read(folders, first), {}
    for start, one, all_views in STARTS:
        if not all(h in res.get((m, t), {}) for t in TASKS for h in (one, all_views)):
            continue
        runs = {(t, h): runs_by_index(res[m, t][h][0]) for t in TASKS for h in (one, all_views)}
        both = {t: sorted(set(runs[t, one]) & set(runs[t, all_views])) for t in TASKS}
        if min(map(len, both.values())) < least:
            continue
        by = {r["task"]: r for r in compare(folders, all_views, [one], a.reps, first) if r["model"] == m}
        v = [[float(np.mean([runs[t, h][i] for i in both[t]])) for t in TASKS] for h in (one, all_views)]
        cells[start] = [[f"{x:.2f}" for x in [*w, float(np.mean(w))]] for w in v] + [[*(signed(by[t]["mean"], sure(by[t])) for t in TASKS), signed(*pool(list(by.values())))]]
    return cells


def start_table(a):
    """How the head starts (groups of rows) times what it reads: the same start for the [CLS] state alone and for all views of our head, and the difference; the two encoders side by side.
    Small from the harness (runs 5 to 9), base from the lab: the 20 runs of 8.39 and 8.42; before they are there, the older ones without the collapsed runs (8.26)."""
    sides = [(m, start_cells(a, m, folders, first, least)) for m, folders, first, least in (("helabert_small_new", FOLDERS, 5, 5), ("helabert_base", OWN if os.path.isdir(OWN[0]) else LAB, 0, 3)) if os.path.isdir(folders[0])]
    sides, body = [(m, cells) for m, cells in sides if cells], []
    for start, *_ in STARTS:
        if any(start in cells for _, cells in sides):
            heading(body, start, 1 + 5 * len(sides))
            body += [rows_of([label, *(c for _, cells in sides for c in (cells[start][k] if start in cells else ["--"] * 5))]) for k, label in enumerate((r"\texttt{[CLS]}", "all views", "difference"))]
    if body:
        lines = [(2 + 5 * i, 6 + 5 * i) for i in range(len(sides))]
        table(os.path.join(a.out, "start.tex"), "@{}l" + "rrrrr" * len(sides) + "@{}",
              "".join(rf" & \multicolumn{{5}}{{c}}{{{MODELS[m]}}}" for m, _ in sides) + r" \\" + "\n" + "".join(rf"\cmidrule(lr){{{i}-{j}}}" for i, j in lines) + "\n" + " & ".join(["Head reads", *[*TASKS.values(), "mean"] * len(sides)]), body)


def again_table(a):
    """The second experiment on HelaBERT-base (8.47): 40 further runs of the standard head and of our architecture, both trained from the best constant prediction (step 1), and of our solved head (step 2)"""
    m = "helabert_base"
    if not os.path.isdir(AGAIN[0]):
        return
    res, body = bootstrap.read(AGAIN, 0), []
    runs = {(t, h): runs_by_index(res[m, t][h][0]) for t in TASKS for h in ("head_V3clsz", "head_V3zerob", "head_V3") if h in res.get((m, t), {})}
    for h, label in (("head_V3clsz", "Standard"), ("head_V3zerob", "Ours, trained"), ("head_V3", "Ours, solved")):
        if not all((t, h) in runs for t in TASKS):
            continue
        v = [float(np.mean([runs[t, h][i] for i in runs[t, h] if i in runs[t, "head_V3clsz"]])) for t in TASKS]
        body.append(rows_of([label, *(f"{x:.2f}" for x in [*v, float(np.mean(v))])]))
        if h != "head_V3clsz":
            by = {r["task"]: r for r in compare(AGAIN, h, ["head_V3clsz"], a.reps, 0) if r["model"] == m}
            body.append(rows_of([r"\quad lead", *(signed(by[t]["mean"], sure(by[t])) for t in TASKS), signed(*pool(list(by.values())))]))
    if len(body) > 1:
        table(os.path.join(a.out, "again.tex"), "@{}lrrrrr@{}", "Head & " + " & ".join(TASKS.values()) + " & mean", body)


def failed(parts):
    """How many of these runs broke at the first attempt: they were repeated, or, where nothing is repeated, are broken themselves."""
    return sum(bool(x.get("attempt") or x.get("broken")) for part in parts for x in part)


def encoder_table(a):
    """The other encoders, two side by side: for every head its scores, the lead of our head over it, and how many of its 20 runs broke at the first attempt (the scores are those of the repeats)."""
    rows, res, body, blocks = compare(ENC, "head_V3", [h for h, _ in ENC_HEADS[:-1]], a.reps, models=OTHERS), bootstrap.read(ENC, 0), [], []
    by = {(r["model"], r["other"], r["task"]): r for r in rows}
    for m, name in OTHERS.items():
        runs = {h: [res[m, t][h][0]["runs"] for t in TASKS if h in res.get((m, t), {})] for h, _ in ENC_HEADS}
        have = [h for h, _ in ENC_HEADS if len(runs[h]) == len(TASKS) and all(len(x) == 5 for x in runs[h])]
        if "head_V3" not in have:
            continue
        table_ = []
        for h in have:
            v = [float(np.mean(list(runs_by_index(res[m, t][h][0]).values()))) for t in TASKS]
            table_.append([*v, float(np.mean(v))])
        columns = zip(*(scores(c) for c in zip(*table_)))
        blocks.append((name, {h: [*cells, "" if h == "head_V3" else signed(*pool([by[m, h, t] for t in TASKS])), str(failed(runs[h]))] for h, cells in zip(have, columns)}))
    for k in range(0, len(blocks), 2):
        two = blocks[k:k + 2]
        body += ([r"\midrule"] if body else []) + [rows_of(["", *(rf"\multicolumn{{7}}{{c}}{{{name}}}" for name, _ in two)]), "".join(rf"\cmidrule(lr){{{2 + 7 * i}-{8 + 7 * i}}}" for i in range(len(two))),
                                                   rows_of(["Head", *([*TASKS.values(), "mean", r"$\Delta$ Ours", "f."] * len(two))]), r"\midrule"]
        body += [rows_of([label, *(c for _, block in two for c in block.get(h, ["--"] * 7))]) for h, label in ENC_HEADS if any(h in block for _, block in two)]
    if body:
        table(os.path.join(a.out, "encoders.tex"), "@{}l" + "rrrrrrr" * min(2, len(blocks)) + "@{}", None, body)


def encoder_parts(a):
    """The parts of our head on the other encoders: variant minus our head, mean over the tasks (three for the variant without token relations). Up to two encoders: one line per part, for one
    column of the page; more: one line per encoder, for a table over both columns."""
    rows, cell = compare(ENC, "head_V3", [h for h, _ in PARTS], a.reps, models=OTHERS), {}
    models = [m for m in OTHERS if len({r["other"] for r in rows if r["model"] == m}) > 1]
    for h, _ in PARTS:
        full = {"sa", "nhp", "sts"} if h == "head_V3norel" else set(TASKS)
        for m in models:
            have = {r["task"]: r for r in rows if r["model"] == m and r["other"] == h}
            if set(have) == full:
                v, s = pool(list(have.values()))
                cell[m, h] = signed(-v, s)
    parts, path = [(h, label) for h, label in PARTS if any((m, h) in cell for m in models)], os.path.join(a.out, "encoder_parts.tex")
    if parts and len(models) < 3:
        table(path, "@{}l" + "r" * len(models) + "@{}", " & ".join(["", *(OTHERS[m] for m in models)]), [rows_of([label, *(cell.get((m, h), "--") for m in models)]) for h, label in parts])
    elif parts:
        table(path, "@{}l" + "r" * len(parts) + "@{}", " \\\\\n".join(" & ".join(["", *(SHORT[h][k] for h, _ in parts)]) for k in (0, 1)),
              [rows_of([OTHERS[m], *(cell.get((m, h), "--") for h, _ in parts)]) for m in models])


def settings_table(a):
    """Six columns with the settings of the authors' public models: scores and the lead of our head; beside it the lead with the settings of the paper's text (the runs of seeds.tex and
    encoders.tex), and the runs that broke at the first attempt."""
    names = {**MODELS, **OTHERS}; vs = [h for h, _ in ENC_HEADS[:3]]                                            # noqa: E702
    res, body = bootstrap.read(SET8, 0), []
    models = [m for m in names if all(len(res.get((m, t), {}).get("head_V3", [{"runs": []}])[0]["runs"]) == 5 for t in TASKS)]
    if not models:
        return
    here = {(r["model"], r["other"], r["task"]): r for r in compare(SET8, "head_V3", vs, a.reps, models=models)}
    there = {(r["model"], r["other"], r["task"]): r for f in (OWN, ENC) if os.path.isdir(f[0]) for r in compare(f, "head_V3", vs, a.reps, models=models)}
    for m in models:
        have = [(h, label) for h, label in ENC_HEADS if all(len(res[m, t].get(h, [{"runs": []}])[0]["runs"]) == 5 for t in TASKS)]
        heading(body, names[m], 9)
        table_ = [[float(np.mean(list(runs_by_index(res[m, t][h][0]).values()))) for t in TASKS] for h, _ in have]
        columns = zip(*(scores(c) for c in zip(*([*v, float(np.mean(v))] for v in table_))))
        for (h, label), cells in zip(have, columns):
            leads = ["" if h == "head_V3" else signed(*pool([d[m, h, t] for t in TASKS])) if all((m, h, t) in d for t in TASKS) else "--" for d in (here, there)]
            body.append(rows_of([label, *cells, *leads, str(failed([res[m, t][h][0]["runs"] for t in TASKS]))]))
    table(os.path.join(a.out, "settings.tex"), "@{}lrrrrrrrr@{}", " & ".join(["Head", *TASKS.values(), "mean", r"$\Delta$ Ours", r"$\Delta$, text", "failed"]), body)


def paper_table(a):
    from paper_report import collapsed, corrected_t, holm
    R = defaultdict(dict)                                                       # (protocol, model, task) -> (head, run) -> record
    for fn in a.paper:
        for r in map(json.loads, open(fn)):
            task, _, mode = r["task"].partition(":")
            R[mode, r["model"], task][r["head"], r["run"]] = r
    heads, modes, body = ("A", "V1", "V3"), ("paper-e1", "paper"), []
    value = lambda c, h, i: 100 * R[c][h, i]["last"]                                                         # noqa: E731

    def difference(cells, h):
        """V3 - h, averaged over the cells per seed: mean and corrected p."""
        seeds = [i for i in range(5) if all((x, i) in R[c] for c in cells for x in ("V3", h))]
        r = [next(iter(R[c].values())) for c in cells]
        mean, _, _, p = corrected_t([float(np.mean([value(c, "V3", i) - value(c, h, i) for c in cells])) for i in seeds],
                                    float(np.mean([x["n_test"] / x["n_train"] for x in r])))
        return mean, p
    full = [(m, t) for m in MODELS for t in PAPER if all(len([1 for i in range(5) if (h, i) in R[mode, m, t]]) == 5 for h in heads for mode in modes)]
    if not full:
        return
    p = {(mode, h): dict(zip(full, holm([difference([(mode, *c)], h)[1] for c in full]))) for mode in modes for h in ("A", "V1")}
    for m in MODELS:
        have = [t for q, t in full if q == m]
        if have:
            heading(body, MODELS[m], 11)
        for t in have + ["mean"] * (len(have) > 1):
            line = [PAPER.get(t, "mean")]
            for mode in modes:
                cells = [(mode, m, x) for x in (have if t == "mean" else [t])]
                line += [s + r"$^{\dagger}$" * any(collapsed(R[c][h, i]) for c in cells for i in range(5)) for h, s in zip(heads, scores(
                    [float(np.mean([value(c, h, i) for c in cells for i in range(5)])) for h in heads]))]
                for h in ("A", "V1"):
                    d, q = difference(cells, h)
                    line.append(signed(d, (q if t == "mean" else p[mode, h][m, t]) < .05))
            body.append(rows_of(line))
    table(os.path.join(a.out, "paper.tex"), "@{}lrrrrrrrrrr@{}", r" & \multicolumn{5}{c}{One epoch} & \multicolumn{5}{c}{All epochs} \\" + "\n"
          + r"\cmidrule(lr){2-6}\cmidrule(l){7-11}" + "\n" + "Task" + r" & Std. & Publ. & Ours & $\Delta$ Std. & $\Delta$ Publ." * 2, body)


def few_table(a):
    """One row per task, the two numbers of training rows side by side: scores, and our head minus the standard head, the default head (the better of its two learning
    rates on average, plan 8.10) and the standard head whose last layer starts at the best constant prediction."""
    body, sizes, res = [], (250, 1000), bootstrap.read(LAB, 0)
    mean = lambda m, t, h: float(np.mean(list(runs_by_index(res[m, t][h][0]).values())))                   # noqa: E731
    parts = {}
    for n in sizes:
        ref, others = f"head_V3_n{n}", [f"head_{h}_n{n}" for h in ("A", "P", "P_hlr1e-3", "V3clsz")]
        for r in compare(LAB, ref, others, a.reps):
            parts.setdefault((r["model"], n), {})[r["task"], r["other"]] = r
    for m in MODELS:
        if any(len(parts.get((m, n), {})) < 4 * len(TASKS) for n in sizes):
            continue
        lines = {t: [TASKS.get(t, t)] for t in [*TASKS, "mean"]}
        for n in sizes:
            by, ref = parts[m, n], f"head_V3_n{n}"
            default = max((f"head_P_n{n}", f"head_P_hlr1e-3_n{n}"), key=lambda h: np.mean([mean(m, t, h) for t in TASKS]))
            heads = [f"head_A_n{n}", default, f"head_V3clsz_n{n}"]
            for t, line in lines.items():
                some = list(TASKS) if t == "mean" else [t]
                line += scores([float(np.mean([mean(m, x, h) for x in some])) for h in [*heads, ref]])
                line += [signed(*pool([by[x, h] for x in some])) if t == "mean" else signed(by[t, h]["mean"], sure(by[t, h])) for h in heads]
        if body:
            heading(body, MODELS[m], 15)
        body += [rows_of(line) for line in lines.values()]
    if body:
        body.insert(-1, r"\midrule")
        table(os.path.join(a.out, "few.tex"), "@{}lrrrrrrrrrrrrrr@{}", r" & \multicolumn{7}{c}{250 training rows} & \multicolumn{7}{c}{1{,}000 training rows} \\" + "\n"
              + r"\cmidrule(lr){2-8}\cmidrule(l){9-15}" + "\n" + "Task" + r" & Std. & Def. & Const. & Ours & $\Delta$ Std. & $\Delta$ Def. & $\Delta$ Const." * 2, body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_v3/tex")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--paper", nargs="*", default=[])
    a = ap.parse_args()
    if not a.paper:
        import glob
        a.paper = sorted(glob.glob("v3/paper_*.jsonl"))
    os.makedirs(a.out, exist_ok=True)
    main_table(a)
    difference_table(a, "heads.tex", HEADS, 5, 1)
    difference_table(a, "parts.tex", PARTS, 5, -1)
    difference_table(a, "seeds.tex", SEEDS, 0, 1, lab_only=True)
    start_table(a)
    again_table(a)
    paper_table(a)
    few_table(a)
    if os.path.isdir(SET8[0]):
        settings_table(a)
    if os.path.isdir(ENC[0]):
        encoder_table(a)
        encoder_parts(a)
    else:
        main_table(a, "encoders.tex", OTHERS, LAB, LAB_ALL)


if __name__ == "__main__":
    main()
