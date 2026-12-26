#!/usr/bin/env python3
"""Scores the fine-tuned models that the authors of Sinhala-GLUE have published (huggingface.co/sinhala-nlp, SA and STS) on the benchmark's test rows, with their own
heads and their own maximum length, by the same data loaders and metrics as our runs. A yardstick that no training code of ours has touched (ablation_plan.md 8.45).

    python -I score_released.py FOLDER_OF_ONE_MODEL ... [--out FILE]        folders named like the repositories; GPU, a few seconds per model"""
import argparse
import json
import os
import sys
import time

ROOT = "/ml/HelaBERT_train" if os.path.isdir("/ml/HelaBERT_train") else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "dual_pooling_architecture/server")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

import lab  # noqa: E402  (its data loaders and scores)

TASKS = {"sentiment-analysis": "sa", "semantic-textual-similarity": "sts"}


@torch.no_grad()
def outputs(net, ids, pad, size=32):
    order, out = np.argsort([len(x) for x in ids]), None
    for s in range(0, len(ids), size):
        g = order[s:s + size]
        n = max(len(ids[i]) for i in g)
        x, mask = np.full((len(g), n), pad), np.zeros((len(g), n), int)
        for r, i in enumerate(g):
            x[r, :len(ids[i])], mask[r, :len(ids[i])] = ids[i], 1
        z = net(input_ids=torch.tensor(x).cuda(), attention_mask=torch.tensor(mask).cuda()).logits.float().cpu().numpy()
        out = np.zeros((len(ids), z.shape[1]), np.float32) if out is None else out
        out[g] = z
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    for path in map(os.path.normpath, a.folders):
        name = os.path.basename(path)
        task = next(v for k, v in TASKS.items() if k in name)
        with open(os.path.join(path, "model_args.json")) as f:
            args = json.load(f)
        tok = AutoTokenizer.from_pretrained(path)
        net, info = AutoModelForSequenceClassification.from_pretrained(path, output_loading_info=True, torch_dtype=torch.float32)
        lost = [k for k in info["missing_keys"] if "position_ids" not in k]
        if lost:
            raise SystemExit(f"{name}: weights are missing: {lost}")
        net.cuda().eval()
        _, x, y = lab.DATA[task]()
        ids = tok([str(p[0]) for p in x], [str(p[1]) for p in x], truncation=True, max_length=args["max_seq_length"])["input_ids"]
        t0, z, y = time.time(), outputs(net, ids, tok.pad_token_id), np.array(y)
        names = np.array(args["labels_list"])                               # the model's own order of the classes
        score = float(lab.spearmanr(y, z[:, 0])[0]) if task == "sts" else float(lab.f1_score(y, names[z.argmax(1)], average="macro"))
        rec = {"model": name, "task": task, "test": score, "rows": len(y), **{k: args[k] for k in ("learning_rate", "train_batch_size", "num_train_epochs", "max_seq_length")},
               "cut": float(np.mean([len(v) == args["max_seq_length"] for v in ids])), "labels": args["labels_list"], "test_out": z.round(5).tolist()}
        print(f"{name}: {task} test {100 * score:.2f} ({len(y)} rows, {100 * rec['cut']:.0f}% cut at {args['max_seq_length']}; trained with batches of {args['train_batch_size']} at {args['learning_rate']:g}; {time.time() - t0:.0f} s)", flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
