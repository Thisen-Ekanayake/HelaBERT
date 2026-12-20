#!/usr/bin/env python3
"""Evaluate a model on SINHALA-GLUE the way Ranasinghe et al. (ACL 2025) evaluated Raja / Koliya / Mahasen.

Uses the authors' code (eval/Sinhala-GLUE, github.com/Sinhala-NLP/Sinhala-GLUE @ e9ef487): their
TextClassificationModel / TokenClassificationModel, their metric functions, and each task's data preparation from
sinhala_glue/tasks/*/run_experiment.py. On top of that, the settings the paper states (Sec. 6.1) for all models:

  - AdamW, weight decay 1e-8, lr 2e-5, warmup ratio 0.06, 5 epochs, batch size 32 (8 x 4 gradient accumulation),
    max length 512, fp16 (torch.cuda.amp)
  - dev set = one fifth of the train rows, split off before training: train_test_split(test_size=0.2,
    random_state=777 * i) for runs i = 0..4, manual_seed 777 (as in the repo scripts)
  - the best checkpoint on the dev set by the task's target metric (macro F1, or Spearman for STS) is the one
    evaluated on test
  - token tasks: if a prediction is shorter than the sentence (input cut at 512 sub-tokens), it is filled with
    'O' / 'not offensive' to the target length

Where the repo scripts differ from the paper, the paper is followed:
  - the scripts use batch 8 and per-script learning rates (1e-4 .. 1e-6); the paper fixes lr 2e-5 / batch 32
  - the scripts predict with the final model, not the best dev checkpoint; best_model_dir is reloaded here
  - the OLD and OTD scripts load the SA / NER data (copy-paste bug); here they use SOLD (sentence label, and
    token rationales: 1 -> OFF, 0 -> NOT; a tweet without rationales is all NOT)
  - eval-during-training intervals (repo: 200 / 150 / 120 steps at batch 8) are scaled to batch 32 (50 / 38 / 30)
    so the dev set is checked as often per example seen
Not method-relevant, changed for disk/speed only: no intermediate checkpoints, no optimizer state saved, no wandb.

Models load with trust_remote_code=True: HelaBERT folders from eval/make_hf_model.py carry HelaBertTokenizer
(eval/tokenization_helabert.py), which adds [CLS]/[SEP] like the pretraining windows. Folders packaged before that
fix used plain BertGenerationTokenizer, so SA/OLD/NHP/STS ran without [CLS]/[SEP] (NER/OTD add them in the GLUE code).
Such a folder still loads under trust_remote_code=True, so every tokenizer loaded here (the model's, and the best
checkpoint's before the test predictions) must give [CLS] a [SEP] and [CLS] a [SEP] b [SEP], or the run stops.

Output: <out>/<model folder name>/<task>/results.json, rewritten after every run ("complete" stays false until the
last one), and one run<i>/ folder per run. A task folder that already holds anything is refused unless --overwrite
is given, which deletes that folder before the task runs.

Usage (from the project root):
  eval/.venv/bin/python eval/run_sinhala_glue.py --task sa --model eval/models/helabert_base
  tasks: sa old nhp sts ner otd (or "all")
"""
import argparse
import ast
import gc
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "eval/Sinhala-GLUE")
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset, load_dataset  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from sinhala_glue.config.model_args import TextClassificationArgs, TokenClassificationArgs  # noqa: E402
from sinhala_glue.tasks.semantic_textual_similarity.evaluation import pearson_corr, spearman_corr, rmse  # noqa: E402
from sinhala_glue.tasks.sentiment_analysis.evaluation import macro_f1, weighted_f1  # noqa: E402
from sinhala_glue.text_classification.text_classification_model import TextClassificationModel  # noqa: E402
from sinhala_glue.token_classification.token_classification_model import TokenClassificationModel  # noqa: E402

DATA = os.path.join(ROOT, "data/sinhala-glue")
TASKS = ["sa", "old", "nhp", "sts", "ner", "otd"]


def load(name, split):
    # the local copies are clones of the HF dataset repos the scripts load (sinhala-nlp/<name>)
    return Dataset.to_pandas(load_dataset(os.path.join(DATA, name), split=split))


# ---------------------------------------------------------------- data, as in sinhala_glue/tasks/*/run_experiment.py

def data_sa():
    train, test = load("sinhala-sentiment-analysis", "train"), load("sinhala-sentiment-analysis", "test")
    train = train.rename(columns={"comment_phrase": "text_a", "body": "text_b", "comment_sentiment": "labels"}).dropna()
    test = test.rename(columns={"comment_phrase": "text_a", "body": "text_b"}).dropna()
    train = train[["text_a", "text_b", "labels"]]
    to_predict = list(map(list, zip(test["text_a"].to_list(), test["text_b"].to_list())))
    return train, to_predict, test["comment_sentiment"].tolist()


def data_nhp():
    train, test = load("sinhala-headline-prediction", "train"), load("sinhala-headline-prediction", "test")
    train = train.rename(columns={"headline": "text_a", "news_content": "text_b", "is_headline": "labels"}).dropna()
    test = test.rename(columns={"headline": "text_a", "news_content": "text_b"}).dropna()
    train = train[["text_a", "text_b", "labels"]]
    to_predict = list(map(list, zip(test["text_a"].to_list(), test["text_b"].to_list())))
    return train, to_predict, test["is_headline"].tolist()


def data_sts():
    train, test = load("semantic-textual-similarity", "train"), load("semantic-textual-similarity", "test")
    train = train.rename(columns={"sentence1": "text_a", "sentence2": "text_b", "similarity": "labels"}).dropna()
    test = test.rename(columns={"sentence1": "text_a", "sentence2": "text_b"}).dropna()
    train = train[["text_a", "text_b", "labels"]]
    to_predict = list(map(list, zip(test["text_a"].to_list(), test["text_b"].to_list())))
    return train, to_predict, test["similarity"].tolist()


def data_old():
    # paper: OLD = SOLD sentence-level labels, input "[CLS] Tweet" (Table 4)
    train, test = load("SOLD", "train"), load("SOLD", "test")
    train = train.rename(columns={"text": "text", "label": "labels"})[["text", "labels"]].dropna()
    test = test.dropna(subset=["text", "label"])
    return train, test["text"].tolist(), test["label"].tolist()


def convert_to_list(input_string):  # as in the NER script
    return input_string[1:-1].split(", ")


def ner_sentences(df):
    return [(r["id"], convert_to_list(r["tokens"]), convert_to_list(r["ner_tags"])) for _, r in df.iterrows()]


def otd_sentences(df):
    out = []
    for _, r in df.iterrows():
        words = r["tokens"].split(" ")
        rat = ast.literal_eval(r["rationales"])
        tags = ["OFF" if x == 1 else "NOT" for x in rat] if rat else ["NOT"] * len(words)
        out.append((r["post_id"], words, tags))
    return out


def to_word_df(sentences):
    """As convert_df in the NER script: one row per (sentence_id, word, label), zip-truncated."""
    rows = [[sid, w, t] for sid, words, tags in sentences for w, t in zip(words, tags)]
    return pd.DataFrame(rows, columns=["sentence_id", "words", "labels"])


def data_ner():
    return ner_sentences(load("named-entity-recognition", "train")), ner_sentences(load("named-entity-recognition", "test"))


def data_otd():
    return otd_sentences(load("SOLD", "train")), otd_sentences(load("SOLD", "test"))


def flat_macro_f1(y_true, y_pred):
    """Token tasks, as the scripts score test: sklearn macro F1 over all words (lists of per-sentence lists)."""
    return f1_score([t for s in y_true for t in s], [p for s in y_pred for p in s], average="macro")


# ---------------------------------------------------------------- settings

TASK_CFG = {
    #       kind     labels_list                          num_labels  eval_steps  target metric
    "sa":  ("text",  ["NEUTRAL", "POSITIVE", "NEGATIVE"], 3,          50,         "macro_f1"),
    "old": ("text",  ["NOT", "OFF"],                      2,          50,         "macro_f1"),
    "nhp": ("text",  None,                                2,          50,         "macro_f1"),
    "sts": ("reg",   None,                                1,          38,         "spearman_corr"),
    "ner": ("token", ["ORG", "PER", "LOC", "O"],          None,       30,         "macro_f1"),
    "otd": ("token", ["NOT", "OFF"],                      None,       30,         "macro_f1"),
}
FILL_TAG = {"ner": "O", "otd": "NOT"}


def make_args(cls, task, model_dir, out_dir, a):
    kind, labels_list, _, eval_steps, metric = TASK_CFG[task]
    args = cls()
    # paper, Sec. 6.1
    args.optimizer = "AdamW"
    args.weight_decay = 1e-8
    args.learning_rate = 2e-5
    args.warmup_ratio = 0.06
    args.num_train_epochs = a.epochs
    args.train_batch_size = 8
    args.gradient_accumulation_steps = 4  # 8 x 4 = 32
    args.max_seq_length = 512
    args.fp16 = True
    # repo scripts
    args.manual_seed = 777
    args.evaluate_during_training = True
    args.evaluate_during_training_verbose = True
    args.evaluate_during_training_steps = eval_steps
    args.logging_steps = eval_steps
    args.use_multiprocessing = False
    args.use_multiprocessing_for_evaluation = False
    args.overwrite_output_dir = True
    args.model_name = model_dir
    args.model_type = "auto"
    if labels_list:
        args.labels_list = labels_list
    if kind != "token":
        args.regression = kind == "reg"
    # best dev checkpoint by the target metric
    args.save_best_model = True
    args.early_stopping_metric = metric
    args.early_stopping_metric_minimize = False
    args.use_early_stopping = False
    # disk / speed only
    args.save_eval_checkpoints = False
    args.save_model_every_epoch = False
    args.save_optimizer_and_scheduler = False
    args.save_steps = -1
    args.output_dir = out_dir
    args.best_model_dir = os.path.join(out_dir, "best_model")
    args.cache_dir = os.path.join(out_dir, "cache")
    args.tensorboard_dir = os.path.join(out_dir, "tb")
    args.wandb_project = None
    if a.max_train:
        args.evaluate_during_training_steps = 2
    return args


# ---------------------------------------------------------------- checks and output

FRAMING_TEXTS = ("මම ගෙදර යමි", "කොළඹ නගරය")  # any two texts


def check_framing(tokenizer, path, log=False):
    """Stop unless the tokenizer frames inputs like the pretraining windows: [CLS] a [SEP] and [CLS] a [SEP] b [SEP].
    The text tasks get this from the tokenizer; the token tasks build it from its cls_token / sep_token."""
    a, b = FRAMING_TEXTS
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    ids_a, ids_b = (tokenizer.convert_tokens_to_ids(tokenizer.tokenize(t)) for t in (a, b))
    want = ([cls] + ids_a + [sep], [cls] + ids_a + [sep] + ids_b + [sep])
    got = (tokenizer(a)["input_ids"], tokenizer(a, b)["input_ids"])
    if None in (cls, sep) or tokenizer.unk_token_id in (cls, sep) or got != want:
        sys.exit(f"{path}: {type(tokenizer).__name__} does not frame inputs as [CLS] a [SEP] b [SEP]; a pair comes "
                 f"out as {tokenizer.convert_ids_to_tokens(got[1])}. Repackage it with eval/make_hf_model.py.")
    if log:
        print(f"   {type(tokenizer).__name__}: inputs framed as {tokenizer.cls_token} a {tokenizer.sep_token} b "
              f"{tokenizer.sep_token}", flush=True)


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def task_dir_of(a, task):
    return os.path.join(a.out, os.path.basename(os.path.normpath(a.model)), task)


def write_results(task_dir, task, metric, runs, a):
    """Write <task_dir>/results.json for the runs so far; "complete" is false until all a.runs runs are in."""
    vals = np.array([r["test"][metric] for r in runs])
    summary = {"task": task, "model": os.path.abspath(a.model), "metric": metric, "runs": runs,
               "complete": len(runs) == a.runs,
               "mean": float(vals.mean()), "std": float(vals.std()), "max": float(vals.max()),  # std: ddof=0
               "settings": {"lr": 2e-5, "batch": 32, "epochs": a.epochs, "warmup_ratio": 0.06, "weight_decay": 1e-8,
                            "max_len": 512, "fp16": True, "n_runs": a.runs, "max_train": a.max_train}}
    path = os.path.join(task_dir, "results.json")
    with open(path + ".tmp", "w") as f:  # write, then rename: a crash never leaves a half-written file
        json.dump(summary, f, indent=1)
    os.replace(path + ".tmp", path)
    return summary


def run_task(task, a):
    kind, labels_list, num_labels, _, metric = TASK_CFG[task]
    task_dir = task_dir_of(a, task)
    if a.overwrite and os.path.isdir(task_dir):
        print(f"== {task}: --overwrite, deleting {task_dir}", flush=True)
        shutil.rmtree(task_dir)  # without --overwrite, main() refuses a task folder that holds anything
    os.makedirs(task_dir, exist_ok=True)
    cuda = torch.cuda.is_available()

    if kind == "token":
        train_sents, test_sents = data_ner() if task == "ner" else data_otd()
        test_gold = [tags[:len(words)] for _, words, tags in test_sents]  # zip-truncated, as convert_df
        to_predict = [words for _, words, _ in test_sents]
        n_train = len(train_sents)
    else:
        train, to_predict, test_gold = {"sa": data_sa, "old": data_old, "nhp": data_nhp, "sts": data_sts}[task]()
        n_train = len(train)
    print(f"== {task}: {n_train} train rows, {len(to_predict)} test rows", flush=True)

    runs = []
    for i in range(a.runs):
        t0 = time.time()
        out_dir = os.path.join(task_dir, f"run{i}")
        seed = 777 * i  # as the scripts: random_state=model_args.manual_seed * i

        if kind == "token":
            tr_idx, dev_idx = train_test_split(list(range(n_train)), test_size=0.2, random_state=seed)
            tr = to_word_df([train_sents[j] for j in tr_idx][: a.max_train or None])
            dev = to_word_df([train_sents[j] for j in dev_idx][: a.max_train or None])
            args = make_args(TokenClassificationArgs, task, a.model, out_dir, a)
            model = TokenClassificationModel("auto", a.model, args=args, use_cuda=cuda, trust_remote_code=True)
            check_framing(model.tokenizer, a.model, log=i == 0)
            model.train_model(tr, eval_df=dev, macro_f1=flat_macro_f1)
            del model  # off the GPU before the best checkpoint is loaded
            free_gpu()
            best = TokenClassificationModel("auto", args.best_model_dir, args=args, use_cuda=cuda,
                                            trust_remote_code=True)
            check_framing(best.tokenizer, args.best_model_dir)
            preds, _ = best.predict(to_predict, split_on_space=False)
            pred_tags = []
            for words, gold, p in zip(to_predict, test_gold, preds):
                tags = [list(d.values())[0] for d in p]
                tags += [FILL_TAG[task]] * (len(words) - len(tags))  # paper: fill cut-off predictions
                pred_tags.append(tags[:len(gold)])
            y_true = [t for s in test_gold for t in s]
            y_pred = [t for s in pred_tags for t in s]
            scores = {"macro_f1": f1_score(y_true, y_pred, average="macro"),
                      "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
                      "filled_sentences": int(sum(len(p) < len(w) for p, w in zip(preds, to_predict)))}
            dump = {"pred": pred_tags}
        else:
            temp_train, temp_eval = train_test_split(train, test_size=0.2, random_state=seed)
            if a.max_train:
                temp_train, temp_eval = temp_train[: a.max_train], temp_eval[: a.max_train]
            args = make_args(TextClassificationArgs, task, a.model, out_dir, a)
            metrics = (dict(pearson_corr=pearson_corr, spearman_corr=spearman_corr, rmse=rmse) if kind == "reg"
                       else dict(macro_f1=macro_f1, weighted_f1=weighted_f1))
            model = TextClassificationModel("auto", a.model, num_labels=num_labels, args=args, use_cuda=cuda,
                                            trust_remote_code=True)
            check_framing(model.tokenizer, a.model, log=i == 0)
            model.train_model(temp_train, eval_df=temp_eval, **metrics)
            del model  # off the GPU before the best checkpoint is loaded
            free_gpu()
            best = TextClassificationModel("auto", args.best_model_dir, num_labels=num_labels, args=args,
                                           use_cuda=cuda, trust_remote_code=True)
            check_framing(best.tokenizer, args.best_model_dir)
            preds, _ = best.predict(to_predict)
            preds = [p.item() if hasattr(p, "item") else p for p in preds]
            if kind == "reg":
                scores = {"spearman_corr": spearman_corr(test_gold, preds), "pearson_corr": pearson_corr(test_gold, preds),
                          "rmse": float(rmse(test_gold, preds))}
            else:
                scores = {"macro_f1": macro_f1(test_gold, preds), "weighted_f1": weighted_f1(test_gold, preds)}
            dump = {"pred": preds}

        progress = pd.read_csv(os.path.join(out_dir, "training_progress_scores.csv"))
        best_row = progress.loc[progress[metric].idxmax()]
        run = {"run": i, "split_seed": seed, "test": {k: float(v) for k, v in scores.items()},
               "best_dev": {"step": int(best_row["global_step"]), metric: float(best_row[metric])},
               "minutes": round((time.time() - t0) / 60, 1)}
        runs.append(run)
        print(f"   run {i}: test {metric} {scores[metric]:.4f} | best dev {metric} {run['best_dev'][metric]:.4f} "
              f"at step {run['best_dev']['step']} | {run['minutes']} min", flush=True)
        with open(os.path.join(out_dir, "test_predictions.json"), "w") as f:
            json.dump(dump, f)
        summary = write_results(task_dir, task, metric, runs, a)  # after every run, so a crash keeps finished runs
        shutil.rmtree(args.best_model_dir, ignore_errors=True)  # 440 MB each; scores and predictions are kept
        shutil.rmtree(args.cache_dir, ignore_errors=True)
        del best
        free_gpu()

    print(f"== {task}: {metric} mean {summary['mean']:.4f} std {summary['std']:.4f} max {summary['max']:.4f}",
          flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help=f"one of {TASKS} or 'all'")
    ap.add_argument("--model", default=os.path.join(ROOT, "eval/models/helabert_base"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval/outputs"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0, help="smoke test: use only the first N train/dev rows")
    ap.add_argument("--overwrite", action="store_true", help="delete and redo task folders that already hold results")
    a = ap.parse_args()
    tasks = TASKS if a.task == "all" else a.task.split(",")
    taken = [d for d in (task_dir_of(a, t) for t in tasks) if os.path.isdir(d) and os.listdir(d)]
    if taken and not a.overwrite:
        sys.exit("not overwriting existing results in:\n  " + "\n  ".join(taken)
                 + "\npass --overwrite to delete and redo them, or choose another --out")
    for t in tasks:
        run_task(t, a)


if __name__ == "__main__":
    main()
