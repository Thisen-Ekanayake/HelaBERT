#!/usr/bin/env python3
"""Prints a queue file for run_queue.py.
usage: gen_queue.py [--sts-restart-below X] TIER HEAD_LR(or -) HEAD[,HEAD...] [MODELS] [TASKS]
Order: model by model (small_new first), task by task, heads in the given order; 5 runs per job.
--sts-restart-below X: STS lines get the restart rule (8th field): a run whose best dev Spearman is below X is
redone on the same split with a new seed (eval/run_sinhala_glue.py --restart-below)."""
import sys
argv = sys.argv[1:]
restart = "-"
if argv[:1] == ["--sts-restart-below"]:
    restart, argv = argv[1], argv[2:]
tier, head_lr, heads = argv[0], argv[1], argv[2].split(",")
models = (argv[3] if len(argv) > 3 else "helabert_small_new,helabert_base").split(",")
tasks = (argv[4] if len(argv) > 4 else "sa,old,nhp,sts").split(",")
print(f"# {tier}: heads {','.join(heads)}, head lr {head_lr}, 5 runs (ablation_plan.md)"
      + (f"; STS restart rule: best dev < {restart}" if restart != "-" else ""))
print("# tier  model               task  head  head_lr  runs  max_train  restart_below")
for m in models:
    for t in tasks:
        for h in heads:
            line = f"{tier:<7} {m:<19} {t:<5} {h:<5} {head_lr:<8} 5     0"
            print(line + (f"          {restart}" if t == "sts" and restart != "-" else ""))
