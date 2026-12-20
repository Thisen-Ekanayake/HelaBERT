#!/usr/bin/env python3
"""Prints a queue file for run_queue.py. usage: gen_queue.py TIER HEAD_LR(or -) HEAD[,HEAD...] [MODELS] [TASKS]
Order: model by model (small_new first), task by task, heads in the given order; 5 runs per job."""
import sys
tier, head_lr, heads = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
models = (sys.argv[4] if len(sys.argv) > 4 else "helabert_small_new,helabert_base").split(",")
tasks = (sys.argv[5] if len(sys.argv) > 5 else "sa,old,nhp,sts").split(",")
print(f"# {tier}: heads {','.join(heads)}, head lr {head_lr}, 5 runs (ablation_plan.md)")
print("# tier  model               task  head  head_lr  runs  max_train")
for m in models:
    for t in tasks:
        for h in heads:
            print(f"{tier:<7} {m:<19} {t:<5} {h:<5} {head_lr:<8} 5     0")
