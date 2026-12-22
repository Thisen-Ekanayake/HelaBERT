#!/usr/bin/env python3
"""Prints a queue file for run_queue.py.
usage: gen_queue.py [--n-runs R] [--train-rows N] [--sts-restart-below X] [--cls-restart-below SPEC] TIER HEAD_LR(or -)
                    HEAD[,HEAD...] [MODELS] [TASKS]
Order: model by model (small_new first), task by task, heads in the given order; R runs per job (default 5).
--sts-restart-below X: STS lines get the restart rule (8th field): a run whose best dev Spearman is below X is
redone on the same split with a new seed (eval/run_sinhala_glue.py --restart-below).
--cls-restart-below SPEC: the same for the SA, OLD and NHP lines, e.g. const+0.01 (a run whose best dev macro F1
is below the single-class level of its dev split + 0.01).
--train-rows N: a point of the learning curve (the runner's --train-rows N). The options must come in this order."""
import sys
argv = sys.argv[1:]
rows, n_runs = "0", "5"
if argv[:1] == ["--n-runs"]:
    n_runs, argv = argv[1], argv[2:]
if argv[:1] == ["--train-rows"]:
    rows, argv = "n" + argv[1], argv[2:]
restart = {"sts": "-", "cls": "-"}
while argv[:1] in (["--sts-restart-below"], ["--cls-restart-below"]):
    restart[argv[0][2:5]], argv = argv[1], argv[2:]
tier, head_lr, heads = argv[0], argv[1], argv[2].split(",")
models = (argv[3] if len(argv) > 3 else "helabert_small_new,helabert_base").split(",")
tasks = (argv[4] if len(argv) > 4 else "sa,old,nhp,sts").split(",")
print(f"# {tier}: heads {','.join(heads)}, head lr {head_lr}, {n_runs} runs (ablation_plan.md)"
      + (f"; STS restart rule: best dev < {restart['sts']}" if restart["sts"] != "-" else "")
      + (f"; SA/OLD/NHP restart rule: best dev < {restart['cls']}" if restart["cls"] != "-" else ""))
print("# tier  model               task  head  head_lr  runs  max_train  restart_below")
for m in models:
    for t in tasks:
        for h in heads:
            line = f"{tier:<7} {m:<19} {t:<5} {h:<5} {head_lr:<8} {n_runs:<5} {rows}"
            bar = restart["sts" if t == "sts" else "cls"]
            print(line + (f"          {bar}" if bar != "-" else ""))
