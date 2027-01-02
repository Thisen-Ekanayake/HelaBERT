#!/usr/bin/env python3
"""Writes results/index.md: what every result file is, which question it belongs to and where its numbers are used. Counts, encoders, heads and runs are read from the files.

    python results_index.py            write results/index.md
    python results_index.py --check    only look: is every file and every head described, is the index up to date?

A file or a head without a description stops the script (exit code 1): add it to the lists below."""
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from fnmatch import fnmatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results")
SHORT = {"helabert_small_new": "small", "helabert_base": "base", "sinbert_small": "SinBERT-small", "sinbert_large": "SinBERT-large", "xlm_roberta_base": "XLM-R",
         "si_roberta_mc4": "Sinhala-RoBERTa (mC4)", "infoxlm_large": "info-XLM-Large"}
TASKS = ["sa", "old", "nhp", "sts", "category", "source", "style", "sentiment"]

# ------------------------------------------------------------------------------------------------ heads
HEADS = [
    ("Compared in the paper", [
        ("V3", "**the final head**: two views (mean, attention with one query per class) of each text and of the token comparisons, solved in closed form, fixed while the encoder is fine-tuned"),
        ("A", "standard head: linear layer on [CLS]"), ("P", "default head of Hugging Face: a new pooler (dense, tanh) and a linear layer on [CLS]"),
        ("V1", "the dual pooling head as published"), ("F", "dual pooling v2.1, our earlier repair: [CLS], attention and mean over the whole pair, trained"),
        ("B", "[CLS] with a hidden layer, as many parameters as F"), ("A@50, P@50", "A and P with 50 times the learning rate for the head (folder `head_A_hlr1e-3`)"),
        ("V3clsz", "standard head that starts at the best constant prediction, trained"), ("F+z", "v2.1 that starts at the best constant prediction, trained"),
        ("V3zerob", "v3's architecture (random queries) that starts at the best constant prediction, trained"), ("V3auto", "V3 or V3zerob, chosen before training by `choose_start`")]),
    ("Parts of v3", [
        ("V3cls", "[CLS] alone, solved and fixed"), ("V3mean", "mean views only"), ("V3att", "attention views only"), ("V3rand", "attention in random directions"), ("V3norel", "no token comparisons"),
        ("V3seen", "queries that have seen the row's own label"), ("V3train", "solved, then trained along"), ("V3cold", "the architecture alone: random start, trained"),
        ("V3zero", "like V3zerob with the intercept at zero"), ("V3deep", "token states of the embeddings, the middle and the last layer"), ("A0", "standard head, weights start at zero")]),
    ("Older variants of dual pooling v2.1 (tiers T0 to T3)", [
        ("C", "mean only"), ("D", "[CLS] + mean"), ("E", "[CLS] + attention"), ("G", "F without a query"), ("H", "attention + mean, no [CLS]"), ("J", "[CLS] + max + mean")]),
    ("Development versions (dev scores only; definitions in `server/lab_heads.py`)", [
        ("S_*", "each text pooled on its own, trained; `rel`: with relations, `mlp`: with a hidden layer"), ("T_*, T2_*, TB*, TS", "compare tokens first, then pool; B: on two layers, S: standardised, `warm`: closed-form start"),
        ("W", "relations of the pooled vectors, closed-form start"), ("A_warm", "standard head with the closed-form start, trained along"),
        ("EM, EM2, EM3_loo, EM2s", "one to three rounds of the closed-form solution; s: one-standard-error rule"), ("EM_none, EM_none_s, EM_rand, EM_loo", "its controls: no attention, random attention, sharpness by leave-one-out"),
        ("EM2h", "EM2s with honest queries"), ("Zh, Zm", "solved and fixed; Zh is V3, Zm has the mean views only"), ("ZL, ZmL", "every training row against the classifier fitted without it (code in 6cdeb41)"),
        ("L_*", "EM2s with token states of more layers"), ("X@m", "head X with m times the learning rate for the head"), ("X+r1", "solved again after epoch 1")]),
]

# ------------------------------------------------------------------------------------------------ runs of the lab trainer: (title, plan, where used, [(pattern, what)])
LAB = [
    ("The main comparison with a new random start in every run (test)", "8.22 to 8.26", "document 6.1, paper Table `dp-seeds`", [
        ("seeds_s1, seeds_s2", "HelaBERT-small, ten runs"), ("seeds_b1, seeds_b1b, seeds_b2", "HelaBERT-base, five runs, on STS ten (`b1b`: runs 5 to 9)"),
        ("seeds_c1", "the well-started standard head on small"), ("seeds_z1", "the two well-started heads on base")]),
    ("Is it the pooling on HelaBERT-base, too? Twenty new runs per task (test)", "8.39", "document 6.1 and 6.3, paper Tables `dp-seeds` and `dp-start`", [
        ("base20_*", "v3 and the heads with an equally good start"), ("base20b_*", "standard, default and published head on the same runs"), ("base20c_*", "v3's architecture with a random start on the same runs (plan 8.42)")]),
    ("The same question again, a second experiment with forty new runs per task (test)", "8.47", "document 0 and 6.3, paper section `Is it the pooling?` and Table `dp-again`", [
        ("base40_*", "the well-started standard head, v3's architecture from the same start, v3; also with outputs for the rows held out for dev")]),
    ("Parts of the head on HelaBERT-base (test)", "8.24", "document 6.3, paper Table `dp-parts`", [
        ("seeds_c2, seeds_c3", "mean views only; standard and default head with 50 times the rate"), ("seeds_c4, seeds_c5", "[CLS] alone, one view, random attention, random start"),
        ("seeds_c6", "no token comparisons (pairs only)"), ("seeds_c7", "queries that have seen the label; trained along")]),
    ("Other encoders (test)", "8.24, 8.38, 8.40", "document 6.6, paper Table `dp-encoders`", [
        ("seeds_e1, seeds_e3", "SinBERT-small"), ("seeds_e2, seeds_e4", "XLM-R-base"), ("seeds_e5, seeds_e6", "XLM-R-base on NHP: ten more runs, and the well-started standard head"),
        ("enc_sbs_main_*", "SinBERT-small: published and well-started standard head"), ("enc_sbl_main_*", "SinBERT-large: the main heads"), ("enc_mc4_main_*", "Sinhala-RoBERTa (mC4): the main heads"),
        ("enc_sbs_parts_*, enc_sbl_parts_*, enc_mc4_parts_*", "the parts of the head on these encoders"), ("enc_ixl_main_*", "info-XLM-Large: the main heads (plan 8.44)"), ("try_ixl", "trial of info-XLM-Large for memory and time, one epoch, dev only (plan 8.44)"), ("enc_xlm_main_*", "XLM-R-base: the heads that were missing, and repeats of the runs of `seeds_e2`, `e4`, `e6` that broke (plan 8.41)"), ("enc_xlm_parts_*", "XLM-R-base: parts of the head"), ("enc_lr_*", "SinBERT-small at 5e-5 and 1e-4"), ("edge_sb_*", "SinBERT-small on STS at 2e-4 and 4e-4 (plan 8.51)"), ("enc_own_*", "SinBERT-small, and XLM-R-base on NHP, with batches of 8 as the benchmark's authors used them (plan 8.45)")]),
    ("The main comparison with the settings that the benchmark's authors used (test)", "8.46, 8.53", "document 6.5, paper section `Learning rate and length of training`", [
        ("set8_small_*, set8_base_*", "batches of 8 at 1e-5: standard, default and published head, v3"), ("set8_ixl_*", "the same on info-XLM-Large (plan 8.53)")]),
    ("Few training rows, HelaBERT-small (test)", "8.10, 8.24", "document 6.4, paper Table `dp-few`", [("seeds_few_1, seeds_few_2", "250 and 1,000 rows, 500 steps")]),
    ("Every head at its own best learning rate, and longer training, HelaBERT-small (test)", "8.13, 8.15, 8.18, 8.51", "document 6.5, paper section `Learning rate and length of training`", [
        ("lr_sts_*, lr_ap_*, lr_v3_*, lr_v1_*", "2e-5, 5e-5 and 1e-4: standard and default head, v3, published head"), ("edge_hs_*", "STS at 2e-4 and 4e-4 (plan 8.51)"), ("len_*", "STS with 1,000, 2,000 and 4,000 steps at 5e-5 and 1e-4")]),
    ("The four tasks of the HelaBERT paper, with its own settings (test)", "8.6, 8.12, 8.14, 8.16, 8.17, 8.19", "document 6.2 and 6.3, paper Table `dp-paper` and Figure `dp-which`", [
        ("paper_s1, paper_source, paper_style", "small, all epochs: all heads"), ("paper_e1s", "small, one epoch"), ("paper_abl, paper_att, paper_abl_e1, paper_att_e1", "small: [CLS] alone, mean views, attention views"),
        ("paper_zero, paper_zero_e1", "small: the two heads that start at the best constant prediction"), ("paper_b_all, paper_b_rest, paper_b_source, paper_b_source2", "base, all epochs"), ("paper_b_e1, paper_b_e1s", "base, one epoch")]),
    ("Development of v3 (dev scores only, 22 and 23 December; no test row was read)", "8 to 8.11", "document 1 to 5", [
        ("smoke, smoke2, dry", "first tries of the trainer and of the paper's protocol on training rows"), ("move, move2", "how far the head matrices move in a run"),
        ("start, start_a, start_b, lev", "closed-form starts without training, and first runs with them"), ("s1_*", "first round: texts pooled apart, tokens compared, trained or solved"),
        ("c_warm1, c_warm2, c_lr1, c_sts, cs_10", "controls: only the closed-form start on [CLS]; 50 and 10 times the rate for the head"), ("avg_*, rf1", "averages of the weights along a run; solving again after epoch 1"),
        ("layers, m_*, m3_*", "token states of more than one layer"), ("be_*, hs_*", "the head on base; honest queries"), ("h_*, hb_*", "fix the solved head, or train it with 0.1 to 10 times the rate"),
        ("z_*, zb_*", "fixed heads: with and without attention, leave-one-out training")]),
]

# ------------------------------------------------------------------------------------------------ runs of the benchmark harness
TIERS = [("M", "**the primary comparison**: standard, default and v3 with ten runs (plan 8, 8.5; document 6.1; paper Table `dp-main`)"),
         ("V3", "the parts of v3, and faster heads (plan 8, 8.13, 8.19; document 6.3; paper Tables `dp-heads`, `dp-parts`, `dp-start`)"),
         ("T1", "dual pooling v2.1 against the older heads, HelaBERT (plan 1 to 7)"), ("T2", "the parts of v2.1, and the default head"), ("T3", "v2.1 on SinBERT-small, SinBERT-large and XLM-R-base"),
         ("T3-check", "the default head on SinBERT-small, NHP: is our code the reason for the low score? (no)"), ("LC", "first runs with 250 rows and five epochs (plan 8.10; replaced by `seeds_few_*`)"),
         ("T0", "pilot, one run on SA"), ("T-1", "technical test on 64 rows"), ("T3-smoke", "technical test on 64 rows")]

# ------------------------------------------------------------------------------------------------ all other files: (folder, [(patterns, what)])
OTHER = [
    ("", "Results that have nothing to do with dual pooling", [
        ("sinhala_glue_helabert_all.md", "Sinhala-GLUE with the standard head: all HelaBERT models"), ("sinhala_glue_helabert_base.md", "the same, first version, base only"), ("bert_large_lr_review.md", "learning rate for the pre-training of HelaBERT-large")]),
    ("dual_pooling", "Tables of dual pooling v2.1, tiers T1 to T3 (20 to 22 December)", [
        ("summary_T1_T2.md, summary_T3.md", "test mean, restarts, dev score and time of every head"), ("summary_T1_T2.before_restart_rule.md", "the same before broken runs were repeated"),
        ("bootstrap_T1_T2.md, bootstrap_T3.md", "v2.1 (F) minus every other head, with tests"), ("bootstrap_refA_T1_T2.md, bootstrap_refA_T3.md", "standard head minus every other head"), ("bootstrap_refP_T1_T2.md", "default head minus every other head"),
        ("compare_bar04.txt, compare_cls.txt, constant_check.txt", "effect of the rule that repeats broken runs"), ("queue_events.log", "log of the server's queue, first part")]),
    ("dual_pooling/v3/tables", "Tables of v3, written by `server/results_v3.sh` from the raw files (test scores; `.tex`: the same for LaTeX)", [
        ("main.*, claims.md", "primary comparison; all planned claims with both tests"), ("heads.*", "v3 against seven other heads"), ("ablations.*, zero.md, zero_arch.md, zero_std.md", "the parts of v3; heads that start at zero or at the best constant"),
        ("seeds.*, seeds_claims.md, seeds_zero.md, seeds_encoders.*, seeds_runs.log", "own starts: all runs (view 1 of plan 8.26)"), ("seeds_ok*.md, seeds_ok_runs.log", "own starts without failed runs (view 2)"),
        ("seeds_end_*", "own starts without failed and collapsed runs (view 3, used in the text)"), ("own*", "own starts with the twenty new runs on base (plan 8.39, 8.42, 8.43)"), ("base40*", "the second experiment on base with forty new runs (plan 8.47): v3's architecture trained from the best constant against the well-started standard head; `_solved`: v3 itself"), ("enc_*", "the other encoders (plan 8.40, 8.41, 8.44)"), ("set8*", "HelaBERT, SinBERT-small and info-XLM-Large with the settings of the benchmark's authors, batches of 8 at 1e-5 (plan 8.45, 8.46, 8.53)"),
        ("encoders.*, other_encoders.md", "v2.1 and the older heads on the other encoders"), ("lc_*", "250 and 1,000 training rows"), ("lr.md, published*.md, length_sts.md, sts_length.tex", "learning rates, the published head, longer training"),
        ("paper_tasks*", "the paper's four tasks, all epochs and one epoch"), ("paper_parts_*, paper_solved_*, paper_zero_*", "the same: parts and starts (`e0` all epochs, `e1` one epoch)"), ("curves_*", "score after every epoch"),
        ("which_start.*", "solve the head or train it? (implied penalty)"), ("learnt.tex, nhp_start.*", "what the encoder learns; when runs on NHP start to learn"), ("movement.md, stability.md, runs.md", "movement of the head; broken runs; restarts and times"),
        ("cluster_*.txt", "test rows that share a text (SA)"), ("recheck_main.txt, recheck_all.txt, recheck_seeds.txt", "**the recheck of 25 December**: scores and tests again from the raw predictions with independent code"),
        ("paper_tables.log", "log of `paper_tables.py`"), ("tex/*.tex", "the LaTeX tables of the paper section")]),
    ("dual_pooling/v3/lab_dev", "Analyses: why it works (dev rows only), and the outputs of the planned tests of 8.39 to 8.51 (`eval_*`, `released_models*`: test rows)", [
        ("recheck_all_*.txt", "**every stored run checked again**, on the day in the name (output of `server/recheck_all.py`)"),
        ("zero_path_*, zero_start_frozen.txt", "a head trained from zero follows the ridge path (Proposition 10; document 1.1)"), ("hidden_noise_sts.txt, random_start_noise.txt", "what a random start leaves behind in a head (Proposition 6)"),
        ("intercept_sts.jsonl, seeds_sts.jsonl, start_sts_small_dev.jsonl, start_size.jsonl, standard_from_zero.jsonl", "start of the head: intercept, size, seed (plan 8.19 to 8.21)"),
        ("candidates_*", "trained heads with a good start against the solved one (plan 8.21; document 5)"), ("well_started*.jsonl, long_small.jsonl", "a good start for the other heads (plan 8.25, 8.28)"),
        ("collapse_*, stability_831/*", "how and how often the encoder collapses on STS (plan 8.29 to 8.33, 8.35; document 6.8)"), ("start_830/*", "a start between solved and constant (plan 8.30)"), ("groups_834/*", "solving with whole articles left out, SA (plan 8.34)"),
        ("implied_penalty/*", "cost of the implied penalty per encoder (plan 8.35)"), ("again_836/*", "solving once more after training (plan 8.36)"), ("learn_837/*", "what the encoder learns on OLD, NHP and SA (plan 8.37)"),
        ("start_838/*", "solved heads on the untouched encoders (plan 8.38)"), ("eval_base20*", "HelaBERT-base, 20 new runs: output of the planned analysis (plan 8.39; `eval_base20c.md`: the random start, plan 8.42)"), ("eval_base40*", "HelaBERT-base, the second experiment with 40 new runs: output of the planned analysis (plan 8.47; `_step1`: the first evaluation, without v3; `_more`: what was not planned, among it the broken runs)"), ("eval_encoders*", "SinBERT and the other encoders: output of the planned analysis (plan 8.40, 8.41, 8.44)"),
        ("fell_back_infoxlm.md, nhp_start_infoxlm.md, check_infoxlm_own_code.txt", "info-XLM-Large: runs that learn and fall back to one class (plan 8.52), when its runs start to learn, and the planned tests once more with other code"), ("eval_edge*", "STS at larger learning rates: output of the planned analysis (plan 8.51)"), ("eval_set8.md", "HelaBERT with the settings of the benchmark's authors: output of the planned analysis (plan 8.46)"), ("eval_set8_ixl.md, check_infoxlm_b8_own_code.txt, learned_infoxlm.txt", "info-XLM-Large with the settings of the benchmark's authors: output of the planned analysis, the same tests with other code, and which of its runs train (plan 8.53)"), ("eval_settings*, released_models*", "the settings of the benchmark's authors: output of the planned analysis; test scores of their public fine-tuned models (plan 8.45)"), ("encoder_checks/*", "are the public encoders trained? masked words, tokenizers, weights (plan 8.40, 8.44)"), ("checks_dbf205d/*", "outputs of the GPU tests for this version of the code")]),
    ("dual_pooling/v3", "Cost", [("cost.md, cost_runs.jsonl", "parameters, operations and time of the heads; time of complete runs (document 6.7)"), ("cost_before_dbf205d.md", "the same before the code was made faster")]),
    ("dual_pooling/v3/paper", "The paper section (its result is `dual_pooling_architecture/dual_pooling_v3.tex`)", [
        ("method.tex, results_draft.tex", "**the text: edit here**"), ("build.sh, fill_tex.py, m.tex", "build it"), ("section.tex, dual_pooling_v3.pdf", "the built section and a preview"), ("tables/*.tex", "the tables and figures it takes in")]),
    ("dual_pooling/v3/logs", "Logs", [("queue_events.log, labq.log", "every job of the server with its times"), ("tmp_texts_*.tar.gz", "scripts, notes and logs from the scratch folder on the server, packed before it was emptied")]),
    ("dual_pooling/v3/lab", "Queue", [("labq.txt", "the calls that made the lab files")]),
    ("overleaf", "The whole paper (`helabert_overleaf/`): its new tables, numbers and checks, from 31 December", [
        ("HelaBERT_draft.pdf", "**the whole paper as a PDF**, built from the last commit"),
        ("tables.py", "**makes the new tables of the paper from the raw files**: `python tables.py NAME`"), ("published_glue.json", "printed scores of the Sinhala-GLUE paper"),
        ("tokenizer_stats.py, tokenizers.json", "the two tokenizers: tokens per word, unknown tokens"), ("glue_stats.py, glue_stats.json", "rows, words and tokens of the six tasks"),
        ("eval_overlap.py, eval_overlap.json", "which test texts stand in the pre-training corpus"), ("old_seen.py, old_seen.json, old_seen_mask.npz", "OLD: scores on test tweets that stand in the corpus and on new ones"),
        ("per_class.py, per_class.json", "F1, precision and recall per class of every run with an own start"), ("check_proofs.py, check_proofs.json", "simulations for the appendix with the derivations"),
        ("check_solved_head.py", "compares every number of Section 8 with the checked paper section"), ("additions.py, additions_lines.py", "write `helabert_overleaf/ADDITIONS.md` (what each commit added, with line numbers)"),
        ("tools/*, tools/steps/*", "build, look at and commit the paper (`commit.sh`); one script per addition (01 to 28 = commits 2 to 29 of ADDITIONS.md)")]),
]
TOOLS = [("overview.py", "the table of section 0 of the document (every setting in one table)"), ("check_draft.py", "every number of the paper section against the raw records"), ("folders.sh", "score folders S, S2, S3 from the own-start runs, for the scripts below"),
         ("rep_table.py, both_table.py, base_mean.py, base_sts.py, pairs.py, raw_p.py", "tables with own starts (document 6.1, 6.3)"), ("enc_rows.py, enc_table.py, encoder_table.py", "other encoders (6.6)"), ("few_table.py", "few rows (6.4)"),
         ("auto_table.py", "the version that chooses its start (6.3)"), ("nhp_start.py, learnt_table.py", "figure and table of what the encoder learns"), ("cluster_check.py", "rows that share a text (6.9)"),
         ("eval_*.py", "one per plan section: the planned analysis, written before the runs"), ("fell_back.py, learned_ixl.py", "runs that learn and then fall back to one class (plan 8.52); which runs on info-XLM-Large train, with both settings (plan 8.53)"), ("broken_by_score.py, base40_more.py, stuck.py, when.py, family.py, hidden_collapse.py", "broken runs on STS (6.8); `base40_more.py` also what the forty new runs on base say beside the planned analysis (6.3)"),
         ("implied_penalty.py, path_table.py, dropout_gap.py, trace_start.py", "measurements for the theory (1.1)"), ("planned.py, eval_base20.py, eval_base20c.py, own_starts.py, eval_base40.py, eval_encoders.py, eval_settings.py, eval_edge.py", "the new runs on base, on the other encoders, with the settings of the benchmark's authors and at larger learning rates (plan 8.39, 8.42, 8.47, 8.40, 8.45, 8.51)"),
         ("abl_ci.py, base_means.py, d11.py, intercept_report.py, progress.py, report_*.py, start_report.py", "short reports used during the work"), ("run_doc_example.py, same_as_old.py, fast/*", "checks of the code"),
         ("backup.sh, srv, srvbg, srsync, waitmore, wlog, after_lane.sh, known_hosts", "work with the server"),
         ("closing/*/*", "copies of the scripts prepared for the two evaluations of info-XLM-Large (`S` in them is the working folder; `ixl8` is plan 8.53)")]
SKIP = ("index.md",)
problems, used = [], set()


def names(text):
    return [x.strip() for x in text.split(",")]


def span(v):
    out = []
    for x in sorted(set(v)):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in out)


def in_order(v, order):
    return sorted(v, key=lambda x: (order.index(x) if x in order else len(order), x))


KNOWN = [n for _, rows in HEADS for h, _ in rows for n in names(h)]


def described(head):
    h = re.sub(r"\+r\d+$", "", head)
    ok = lambda x: any(fnmatch(x, k) for k in KNOWN)                                                        # noqa: E731
    return ok(h) or "@" in h and ok(h.split("@")[0]) or h != head and ok(h)


def lab_row(pattern, what):
    files = sorted({f for p in names(pattern) for f in glob.glob(os.path.join(ROOT, "dual_pooling/v3/lab", p + ".jsonl"))})
    if not files:
        return None
    R = []
    for f in files:
        used.add(os.path.relpath(f, ROOT))
        with open(f) as fh:
            R += [json.loads(x) for x in fh]
    heads = {r["head"] for r in R}
    problems.extend(f"head {h} in {pattern} has no description" for h in heads if not described(h))
    tasks = {re.split(r":|s\d", r["task"])[0] if not r["task"].startswith("sts") else "sts" for r in R}
    enc = in_order({SHORT.get(r["model"], r["model"]) for r in R}, list(SHORT.values()))
    kind = "test" if any("test" in r for r in R) or any(":paper" in r["task"] and "dry" not in r["task"] for r in R) else "dev"
    again = sum(bool(r.get("attempt")) for r in R)
    return (f"| {', '.join(f'`{p}`' for p in names(pattern))} | {what} | {', '.join(enc)} | {' '.join(t.upper() if len(t) < 4 else t for t in in_order(tasks, TASKS))} | "
            f"{' '.join(in_order(heads, KNOWN))} | {span(r['run'] for r in R)} | {len(R)}{f' ({again} repeats)' if again else ''} | {kind} |")


def tier_row(tier, what):
    enc, heads, tasks, runs, n = set(), set(), set(), set(), 0
    for f in glob.glob(os.path.join(ROOT, "dual_pooling/outputs", glob.escape(tier), "*/*/*/results.json")):
        head, model, task = f.split(os.sep)[-4:-1]
        with open(f) as fh:
            r = json.load(fh)
        enc.add(SHORT.get(model, model)), tasks.add(task), runs.update(x["run"] for x in r["runs"])
        heads.add(re.sub(r"_smoke\d+|_n\d+", "", head[5:]).replace("_hlr1e-3", "@50").replace("_hlr2e-4", "@10"))
        n += len(r["runs"])
    problems.extend(f"head {h} in tier {tier} has no description" for h in heads if not described(h))
    return f"| `{tier}` | {what} | {', '.join(in_order(enc, list(SHORT.values())))} | {' '.join(t.upper() for t in in_order(tasks, TASKS))} | {' '.join(in_order(heads, KNOWN))} | {span(runs)} | {n} |"


def other_rows(folder, rows):
    out = []
    for pattern, what in rows:
        files = sorted({f for p in names(pattern) for f in glob.glob(os.path.join(ROOT, folder, p)) if os.path.isfile(f)})
        used.update(os.path.relpath(f, ROOT) for f in files)
        if files:
            out.append(f"| {', '.join(f'`{p}`' for p in names(pattern))} | {what} |")
    return out


def build():
    L = []
    size = lambda d: sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(os.path.join(ROOT, d)) for f in fs) / 1e6                       # noqa: E731
    L += ["# Index of the results", "",
          f"Written by `dual_pooling_architecture/server/results_index.py` on {time.strftime('%Y-%m-%d %H:%M')}; do not edit by hand. Every file in `results/` is listed here (the script stops if one is missing).",
          "Nothing in this folder is in git. Texts that explain the results: `dual_pooling_architecture/dual_pooling_v3.md` (\"document\"), `ablation_plan.md` (\"plan\": every question with expectation, test and outcome, written before the runs),",
          "`dual_pooling_v3.tex` (\"paper\") and `WORKLOG.md` (every step with its time).", "",
          "## 1. Where to look first", "", "| I want | look at |", "|---|---|",
          "| the result in one table | document, section 0; made by `dual_pooling/v3/tools/overview.py` |",
          "| the paper section as a PDF | `dual_pooling/v3/paper/dual_pooling_v3.pdf` |",
          "| the whole paper, and what was added to it | `overleaf/HelaBERT_draft.pdf`, source `helabert_overleaf/acl_latex.tex`; `helabert_overleaf/ADDITIONS.md`, commit by commit with line numbers |",
          "| the main comparison (ten runs, benchmark harness) | table `dual_pooling/v3/tables/main.md`, raw runs `dual_pooling/outputs/M` |",
          "| the main comparison with other random starts | tables `seeds_end_claims.md` and `seeds_ok.md`, raw runs `dual_pooling/v3/lab/seeds_*.jsonl` |",
          "| proof that the numbers are right | `dual_pooling/v3/lab_dev/recheck_all_*.txt` (the newest), `dual_pooling/v3/tables/recheck_main.txt` (independent code); section 7 says how to run it |",
          "| what a head's name means | section 2 |", "", "## 2. Names of the heads", ""]
    for title, rows in HEADS:
        L += [f"**{title}**", "", "| name | what it is |", "|---|---|"] + [f"| {', '.join(f'`{x}`' for x in names(h))} | {w} |" for h, w in rows] + [""]
    L += ["Tasks: SA (sentiment of a comment on an article), OLD (offensive or not), NHP (does this headline belong to this article?), STS (how similar are two sentences?); category, source, style, sentiment: the four tasks of the HelaBERT paper. "
          "Encoders: small = HelaBERT-small, base = HelaBERT-base.", "",
          f"## 3. Raw runs of the benchmark harness: `dual_pooling/outputs/` ({size('dual_pooling/outputs'):.0f} MB)", "",
          "`<tier>/head_<head>/<encoder>/<task>/results.json` with `run<i>/test_predictions.json` and `run<i>/training_progress_scores.csv` (a repeated run: `run<i>_r<k>`). Seed 777 for all runs, dev split 777 x run. "
          "Made by `eval/run_sinhala_glue.py`, which uses the benchmark's own code. The fine-tuned models are only on the server.", "",
          "| tier | what | encoders | tasks | heads | runs | number of runs |", "|---|---|---|---|---|---|---|"] + [tier_row(t, w) for t, w in TIERS]
    for t in sorted(os.listdir(os.path.join(ROOT, "dual_pooling/outputs"))):
        if t not in dict(TIERS):
            problems.append(f"tier {t} has no description")
    L += ["", f"## 4. Raw runs of our own trainer: `dual_pooling/v3/lab/` ({size('dual_pooling/v3/lab'):.0f} MB)", "",
          "One JSON line per run, written by `server/lab.py` (same protocol, 4 to 5 times faster; `labq.txt` has the calls). Files `seeds_*`, `base20*`, `base40_*`, `set8_*` and `enc_*`: own random start in every run (seed 1000 + run); all others: seed 777, or the paper's five seeds. "
          "Ending of a task: `:250s500` = 250 training rows and 500 steps, `:lr5e-05` = learning rate, `:b8` = batches of 8 instead of 32, `:paper` / `:paper-e1` = the paper's settings with all epochs / one epoch.", ""]
    for title, plan, where, rows in LAB:
        got = [x for x in (lab_row(p, w) for p, w in rows) if x]
        if got:
            L += [f"**{title}.** Plan {plan}; used in {where}.", "", "| file | what | encoder | tasks | heads | runs | records | scores |", "|---|---|---|---|---|---|---|---|"] + got + [""]
    L += ["Fields of a record: `dev` best dev score, `step` its step, `last` last dev score, `curve` all of them, `steps` length of the run, `test` test score of the best checkpoint, `test_out` its outputs, `dev_out` outputs for the rows held out for dev, each half from the checkpoint that was best on the other half (`dev_out_steps`, plan 8.47), "
          "`attempt` 0 for the first try (a broken run is repeated, plan 8.39), `head_params`, `head_move` (movement of each head matrix: cosine with its start, largest change, size of the start), `min` minutes, `start_gb` memory while solving. "
          "Paper tasks: `last` is the test score after the last epoch, `gold` and `pred` the labels.",
          "A run that is in two development files with different scores is not an error: the head was changed in between, or the GPU rounded differently (up to 0.09 points).", "", "## 5. Tables, analyses, paper", ""]
    for folder, title, rows in OTHER:
        got = other_rows(folder, rows)
        if got:
            L += [f"**{title}:** `{folder or 'results'}/`", "", "| file | what |", "|---|---|"] + got + [""]
    L += ["## 6. Scripts beside the results: `dual_pooling/v3/tools/`", "", "| script | what |", "|---|---|"] + other_rows("dual_pooling/v3/tools", TOOLS)
    L += ["", "The other scripts are in git: `dual_pooling_architecture/server/` (trainer, queue, tables, tests of significance), `dual_pooling_architecture/tests/`, `eval/`.", "",
          "## 7. Check or write everything again", "", "```bash", "PY=eval/.venv/bin/python; S=dual_pooling_architecture/server; R=results/dual_pooling",
          "$PY $S/recheck_all.py                                   # every stored run against its raw data, own code (about 20 s)",
          "$PY $S/recheck_main.py                                  # the primary comparison: scores and all tests, own code (5 s)",
          "bash $R/v3/tools/folders.sh /tmp/f                      # own-start runs as score folders S, S2, S3",
          "$PY $S/recheck_main.py /tmp/f/S3 --vs A P V1 V3clsz V3zerob",
          "$PY $R/v3/tools/overview.py /tmp/f                      # the table of section 0 of the document",
          "$PY $R/v3/tools/check_draft.py $R/v3/paper/section.tex  # every number of the paper section",
          "bash $R/v3/paper/build.sh                               # the paper section as LaTeX and PDF",
          "$PY $S/results_index.py                                 # this index", "```", "",
          "All tables of `v3/tables` come from `server/results_v3.sh` (on the server, about 10 minutes). On 25 December 2026 all of them were written again from the raw files and were identical.", "",
          "## 8. Only on the server", "",
          "Folder `/mnt/data-new/helabert_dual_pooling` (address and login: see the file `.ssh`): the fine-tuned models of the harness runs (`outputs/`, about 330 GB, the best checkpoint of every run), dev outputs along some runs (`v3/logits/`), the encoders (`repo/eval/models/`) and all job logs (`v3/logs/`). "
          "The numbers do not need them: the predictions are here."]
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d != "outputs" or os.path.basename(base) != "dual_pooling"]
        for f in files:
            rel = os.path.relpath(os.path.join(base, f), ROOT)
            if rel not in used and rel not in SKIP:
                problems.append(f"no description: {rel}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    text, path = build(), os.path.join(ROOT, "index.md")
    for p in problems:
        print(p)
    body = lambda s: re.sub(r"results_index.py` on [\d :-]+;", "", s)                                        # noqa: E731
    if "--check" in sys.argv:
        with open(path) as f:
            old = body(f.read()) != body(text)
        print("the index is " + ("out of date" if old else "up to date"))
        sys.exit(bool(problems) or old)
    if problems:
        sys.exit(1)
    with open(path, "w") as f:
        f.write(text)
    print(f"written: results/index.md, {len(text.splitlines())} lines")
