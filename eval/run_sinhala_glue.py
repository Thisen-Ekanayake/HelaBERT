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
is given, which deletes that folder before the task runs, or --resume, which keeps the runs results.json lists as
finished (same model and settings required), deletes the folder of a run cut off by a crash, and goes on from
there. Training needs a CUDA GPU; the CPU is allowed only for --max-train smoke tests.

Classification heads (--head, sentence-level tasks SA/OLD/NHP/STS only). Without --head the run is exactly as
before. With --head:
  - P keeps the harness's head (AutoModelForSequenceClassification: the BERT pooler, which these MLM checkpoints
    do not have, so it starts random, then a linear layer). A-J (and A0) replace it with the dual pooling module
    (dual_pooling_architecture/dual_pooling_head.py, VARIANTS), whose head starts from manual_seed alone.
  - The RNG is re-seeded with manual_seed right before training, so every head sees the same data order.
  - --head-lr gives the head's parameters (for P: pooler and classifier) their own peak learning rate.
  - V3 and its ablations (dual_pooling_em.py, EM_VARIANTS) start from a closed-form fit instead of random numbers: before
    training, the encoder goes over the run's own train rows (never dev or test) and the head's attention queries and
    classifier are solved for, with penalties chosen by leave-one-out. The fit is recorded under "start" of the run.
  - For A-J, the best checkpoint also gets per-example diagnostics on the test set (alpha entropy, |W_q c| / |w|,
    each view's logit contribution), saved in run<i>/test_predictions.json and summarised in results.json.

Restart rule (--restart-below X, off by default): a run whose best dev score (the task's target metric) is below X
failed to train (on base STS such runs collapse to a constant prediction), so it is redone on the same dev split
with manual_seed 777 + attempt (attempt 1, 2, ...), up to --max-restarts times. Attempt k > 0 lives in run<i>_r<k>/.
In results.json each run lists its seed, attempt and folder, and the attempts it replaced under failed_attempts; a
run still below X after the last restart is kept and marked failed. With --resume the rule is applied to the runs
an earlier call finished, too, so it can be applied to results made before it existed. Applied again with another
bar (or --max-restarts), it keeps the attempts that bar keeps: attempt k always uses manual_seed 777 + k, so the
recorded attempts are the ones the rule would run, and the first that reaches the bar is kept; attempts recorded
after it are listed under unused_attempts (their folders stay). The result equals that bar applied from the start.
For the classification tasks (sa, old, nhp) the bar can be --restart-below const+M: run i's bar is the macro F1
that predicting a single class gets on its own dev split (the best over the classes), plus M, so a run that never
beats a constant prediction on dev is redone (such runs predict one class throughout). The levels are recorded
in results.json under restart_rule.

Usage (from the project root):
  eval/.venv/bin/python eval/run_sinhala_glue.py --task sa --model eval/models/helabert_base
  tasks: sa old nhp sts ner otd (or "all")
"""
import argparse
import ast
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "eval/Sinhala-GLUE")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(ROOT, "dual_pooling_architecture"))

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
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier, choose_start  # noqa: E402
from dual_pooling_head import VARIANTS, DualPoolingClassifier, pool_stats  # noqa: E402

HEADS = ["P"] + list(VARIANTS) + list(EM_VARIANTS) + ["V3auto"]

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


MANUAL_SEED = 777  # repo scripts; a restart's attempt k uses MANUAL_SEED + k
SOLVE_TRIES, SOLVE_WAIT = 60, 30  # tries to solve a head when the GPU has no memory left, and seconds between them


def make_args(cls, task, model_dir, out_dir, a, manual_seed=MANUAL_SEED):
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
    args.manual_seed = manual_seed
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
    if a.train_rows:  # learning curve: as many steps for every size; dev evaluations every eval_steps only
        args.num_train_epochs = math.ceil(a.steps / math.ceil(a.train_rows / 32))
        args.evaluate_each_epoch = False
    if a.max_train:
        args.evaluate_during_training_steps = 2
    return args


# ---------------------------------------------------------------- checks and output

FRAMING_TEXTS = ("මම ගෙදර යමි", "කොළඹ නගරය")  # any two texts


def check_framing(tokenizer, path, log=False):
    """Stop unless the tokenizer frames inputs like the pretraining windows: [CLS] a [SEP] and [CLS] a [SEP] b [SEP],
    or for RoBERTa-style tokenizers (SinBERT, XLM-R) <s> a </s> and <s> a </s></s> b </s>, as they were pretrained.
    The text tasks get this from the tokenizer; the token tasks build it from its cls_token / sep_token."""
    a, b = FRAMING_TEXTS
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    ids_a, ids_b = (tokenizer.convert_tokens_to_ids(tokenizer.tokenize(t)) for t in (a, b))
    single = [cls] + ids_a + [sep]
    pairs = (single + ids_b + [sep], single + [sep] + ids_b + [sep])  # BERT, RoBERTa
    got = (tokenizer(a)["input_ids"], tokenizer(a, b)["input_ids"])
    if None in (cls, sep) or tokenizer.unk_token_id in (cls, sep) or got[0] != single or got[1] not in pairs:
        sys.exit(f"{path}: {type(tokenizer).__name__} does not frame inputs as [CLS] a [SEP] b [SEP]; a pair comes "
                 f"out as {tokenizer.convert_ids_to_tokens(got[1])}. Repackage it with eval/make_hf_model.py.")
    if log:
        mid = tokenizer.sep_token * (2 if got[1] == pairs[1] else 1)
        print(f"   {type(tokenizer).__name__}: inputs framed as {tokenizer.cls_token} a {tokenizer.sep_token} and "
              f"{tokenizer.cls_token} a {mid} b {tokenizer.sep_token}", flush=True)


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def task_dir_of(a, task):
    return os.path.join(a.out, os.path.basename(os.path.normpath(a.model)), task)


# ---------------------------------------------------------------- classification heads (--head)

def seed_all(seed):
    """Seeds random, numpy, torch and CUDA, as TextClassificationModel.__init__ does."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def head_param_names(model, head):
    """The head's parameters: the dual pooling head, or for P the BERT pooler and the classifier."""
    names = [n for n, _ in model.named_parameters()]
    if head == "P":
        return [n for n in names if n.startswith("classifier.") or ".pooler." in n]
    return [n for n in names if n.startswith("head.")]


def set_head(model, a, num_labels, train, labels_list):
    """Puts head a.head on a harness model before training. Returns what to record for the run: the head's number of
    parameters and, for the EM_VARIANTS, their closed-form start on the train rows (a frame with text_a, text_b or text,
    and labels)."""
    seed, extra = model.args.manual_seed, {}
    if a.head in EM_VARIANTS:
        pair = "text_a" in train.columns
        texts = [train[c].astype(str).tolist() for c in (("text_a", "text_b") if pair else ("text",))]
        ids = model.tokenizer(*texts, truncation=True, max_length=model.args.max_seq_length)["input_ids"]
        y = [labels_list.index(v) if labels_list else v for v in train["labels"]]
        for tries_left in range(SOLVE_TRIES - 1, -1, -1):
            seed_all(seed)  # every try starts from the same state, so waiting for memory changes nothing in the result
            model.model = EMDualPoolingClassifier.from_pretrained(a.model, num_labels=num_labels, pair=pair,
                                                                  tokenizer=model.tokenizer, **EM_VARIANTS[a.head])
            t0 = time.time()
            try:
                model.model.to(model.device)
                extra["start"] = model.model.fit_start(ids, y, model.tokenizer.pad_token_id)
                break
            except RuntimeError as e:  # solving needs up to 4 GB for a moment, and other jobs share the GPU
                if not tries_left or not (isinstance(e, torch.cuda.OutOfMemoryError) or "cusolver" in str(e)):
                    raise
            model.model = None
            free_gpu()
            print(f"   no GPU memory to solve the head, waiting {SOLVE_WAIT} s", flush=True)
            time.sleep(SOLVE_WAIT)
        extra["start"]["seconds"] = round(time.time() - t0, 1)
    elif a.head != "P":
        seed_all(seed)  # the head's initial values depend on manual_seed alone
        model.model = DualPoolingClassifier.from_pretrained(a.model, num_labels=num_labels, tokenizer=model.tokenizer,
                                                            **VARIANTS[a.head])
    names = head_param_names(model.model, a.head)
    if a.head_lr:
        model.args.custom_parameter_groups = [{"params": names, "lr": a.head_lr,
                                               "weight_decay": model.args.weight_decay}]
    seed_all(seed)  # the same data order for every head
    params = dict(model.model.named_parameters())
    return {"n_head_params": sum(params[n].numel() for n in names), **extra}


def pick_head(a, args, hidden, num_labels, train, labels_list):
    """V3auto: V3 (solved) or V3zerob (trained from the best constant prediction), computed from the recipe and the train rows
    before training (choose_start; dual_pooling_v3.md, 6.3). Returns the options with that head, and what to record."""
    y = [labels_list.index(v) if labels_list else v for v in train["labels"]]
    head, rho = choose_start(y, num_labels, hidden, "text_a" in train.columns, args.learning_rate, args.num_train_epochs,
                             args.train_batch_size * args.gradient_accumulation_steps)
    if head != "V3" and "helabert" not in os.path.basename(os.path.normpath(a.model)).lower():
        print(f"warning: V3auto picked {head} (rho {rho:.1f}), but the rule is tested with HelaBERT only. With XLM-R-base on "
              "sts it was 8.8 points worse than V3. Use --head V3 with other encoders.", flush=True)
    return argparse.Namespace(**{**vars(a), "head": head}), {"picked": head, "rho": rho}


def diagnose(best, to_predict, preds, kind, labels_list, batch_size=32, steer_examples=512):
    """pool_stats of the best checkpoint over the test set, tokenised as the harness does (truncated at 512).
    Returns (summary for results.json, per-example lists for test_predictions.json). pred_agree (pred_max_abs_diff
    for STS) compares this pass's predictions with the harness's, as a check that both read the same model.
    With the query (u = w + W_q c), a second pass over the first steer_examples test inputs replaces each input's u
    by the test-set mean u and measures how much attention mass moves (steer_tv); context_dispersion is
    sqrt(mean |u - mean u|^2) / |mean u| over the test set."""
    mdl = best.model
    mdl.eval()
    dev = next(mdl.parameters()).device

    def stats(items, **kw):
        per = {}
        for s in range(0, len(items), batch_size):
            chunk = items[s:s + batch_size]
            texts = ([x[0] for x in chunk], [x[1] for x in chunk]) if isinstance(chunk[0], (list, tuple)) else (chunk,)
            enc = best.tokenizer(*texts, truncation=True, max_length=best.args.max_seq_length, padding=True,
                                 return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                st = pool_stats(mdl, enc["input_ids"].to(dev), enc["attention_mask"].to(dev), **kw)
            for k, v in st.items():
                per.setdefault(k, []).append(v) if k == "context" else per.setdefault(k, []).extend(v)
        return per

    steer = getattr(mdl.head, "query", None) is not None                    # only heads with the attention view
    per = stats(to_predict, return_context=steer)                            # have a query (None for G)
    if kind == "reg":
        summ = {"pred_max_abs_diff": float(np.max(np.abs(np.array(per["pred"], float) - np.array(preds, float))))}
    else:
        ours = [labels_list[p] if labels_list else p for p in per["pred"]]
        summ = {"pred_agree": float(np.mean([str(x) == str(y) for x, y in zip(ours, preds)]))}
    n = np.array(per["n_content"], float)
    summ.update(n_content_mean=float(n.mean()), n_content_median=float(np.median(n)))
    if steer:
        ctx = torch.cat(per.pop("context"))                                   # (n_test, d)
        u_bar = ctx.mean(0)
        summ["context_dispersion"] = float((ctx - u_bar).norm(dim=1).pow(2).mean().sqrt() / u_bar.norm())
        summ["context_cos_mean"] = float(torch.nn.functional.cosine_similarity(ctx, u_bar[None], dim=1).mean())
        per["steer_tv"] = stats(to_predict[:steer_examples], mean_context=u_bar)["steer_tv"]  # first examples only
    for k in ("alpha_entropy", "alpha_eff", "alpha_max", "query_ratio", "steer_tv"):
        if k in per:
            v = np.array(per[k], float)
            summ.update({f"{k}_mean": float(np.nanmean(v)), f"{k}_median": float(np.nanmedian(v))})
    head = mdl.head
    if isinstance(head.classifier, torch.nn.Linear):
        W, H = head.classifier.weight.detach().float(), mdl.encoder.config.hidden_size
        for j, v in enumerate(head.views):
            summ[f"logit_spread_{v}"] = float(np.array(per[f"logit_{v}"]).std(0).mean())  # over examples, mean of C
            summ[f"weight_norm_{v}"] = float(W[:, j * H:(j + 1) * H].norm())
    return summ, per


def settings_of(a):
    return {"lr": 2e-5, "batch": 32, "epochs": a.epochs, "warmup_ratio": 0.06, "weight_decay": 1e-8,
            "max_len": 512, "fp16": True, "n_runs": a.runs, "max_train": a.max_train,
            "head": a.head, "head_lr": a.head_lr,
            **({"train_rows": a.train_rows, "steps": a.steps} if a.train_rows else {})}


def run_dir(run):
    """The folder of a run entry (entries written before the restart rule have no "dir": always run<i>)."""
    return run.get("dir", f"run{run['run']}")


def bar_of(run, a):
    """The restart rule's bar for a run: --restart-below X, or with const+M the best macro F1 that predicting a
    single class gets on the run's own dev split (a.levels, set by run_task), plus M."""
    return a.restart_below if a.restart_margin is None else a.levels[run["run"]] + a.restart_margin


def needs_restart(run, metric, a):
    """Restart rule: the run's best dev score is below its bar and it has restarts left."""
    return (a.restart_below is not None and run["best_dev"][metric] < bar_of(run, a)
            and run.get("attempt", 0) < a.max_restarts)


def select_attempt(run, metric, a):
    """Restart rule, --resume: the run entry as the rule with this bar and --max-restarts would have left it, made
    from the attempts already recorded. Attempt k always runs with manual_seed 777 + k, so these are the attempts
    the rule would have run: the first of attempts 0..max_restarts whose best dev reaches the bar is kept, those
    before it are failed_attempts, and those after it (run under a higher bar or more restarts) are kept apart as
    unused_attempts. If none reaches the bar, the last of them is kept (needs_restart() may then run one more)."""
    kept = {k: v for k, v in run.items() if k not in ("failed_attempts", "unused_attempts")}
    att = sorted(run.get("failed_attempts", []) + [kept] + run.get("unused_attempts", []),
                 key=lambda x: x.get("attempt", 0))
    limit = min(len(att), a.max_restarts + 1)
    bar = bar_of(run, a)
    k = next((j for j in range(limit) if att[j]["best_dev"][metric] >= bar), limit - 1)
    entry = {key: v for key, v in att[k].items() if key != "failed"}
    if entry["best_dev"][metric] < bar:
        entry["failed"] = True
    if k:
        entry["failed_attempts"] = [dict(x, failed=True) for x in att[:k]]
    if att[k + 1:]:
        entry["unused_attempts"] = [{key: v for key, v in x.items() if key != "failed"} for x in att[k + 1:]]
    return entry


def resume_runs(task_dir, task, a):
    """--resume: the runs that an interrupted earlier call of this task finished, read from its results.json (which
    is rewritten, atomically, after every run). It must have been made with the same model and settings; only --runs may
    be larger than it was, to add runs to a finished task. Folders
    of runs it did not finish (and of restart attempts it did not finish) are deleted, so those start over. No (or
    an unreadable) results.json: no run finished. Each run re-seeds, so the resumed runs give the numbers an
    uninterrupted call would have."""
    path = os.path.join(task_dir, "results.json")
    runs = []
    if os.path.isfile(path):
        try:
            with open(path) as f:
                old = json.load(f)
        except ValueError:
            old = None
            print(f"== {task}: --resume: {path} is unreadable, all runs start over", flush=True)
        if old is not None:
            was, now = dict(old.get("settings") or {}), settings_of(a)
            if was.get("n_runs", 0) < now["n_runs"]:
                was["n_runs"] = now["n_runs"]
            if old.get("model") != os.path.abspath(a.model) or was != now:
                sys.exit(f"--resume: {path} was made with another model or other settings: "
                         f"{old.get('model')} {old.get('settings')}; use --overwrite to redo it")
            runs = old["runs"]
            if [r["run"] for r in runs] != list(range(len(runs))):
                sys.exit(f"--resume: {path} holds runs {[r['run'] for r in runs]}, expected 0..{len(runs) - 1}")
    keep = {run_dir(x) for r in runs for x in [r] + r.get("failed_attempts", []) + r.get("unused_attempts", [])}
    for name in sorted(os.listdir(task_dir)) if os.path.isdir(task_dir) else []:
        if (re.fullmatch(r"run\d+(_r\d+)?", name) and name not in keep) or name.endswith(".tmp"):
            print(f"== {task}: --resume: deleting {name}, left unfinished", flush=True)
            p = os.path.join(task_dir, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    return runs


def write_results(task_dir, task, metric, runs, a):
    """Write <task_dir>/results.json for the runs so far; "complete" is false until all a.runs runs are in (and,
    with the restart rule, no run is left that still has to be redone)."""
    vals = np.array([r["test"][metric] for r in runs])
    summary = {"task": task, "model": os.path.abspath(a.model), "metric": metric, "runs": runs,
               "complete": len(runs) == a.runs and not any(needs_restart(r, metric, a) for r in runs),
               "mean": float(vals.mean()), "std": float(vals.std()), "max": float(vals.max()),  # std: ddof=0
               "settings": settings_of(a)}
    if a.restart_below is not None:
        summary["restart_rule"] = {"below": a.restart_below, "max_restarts": a.max_restarts,
                                   "manual_seed": f"{MANUAL_SEED} + attempt",
                                   "failed_attempts": sum(len(r.get("failed_attempts", [])) for r in runs),
                                   "failed_runs": sum(bool(r.get("failed")) for r in runs),
                                   "unused_attempts": sum(len(r.get("unused_attempts", [])) for r in runs)}
        if a.restart_margin is not None:  # const+M: each split's single-class level (the bar is level + M)
            summary["restart_rule"].update(margin=a.restart_margin, levels=[a.levels[i] for i in range(a.runs)])
    path = os.path.join(task_dir, "results.json")
    with open(path + ".tmp", "w") as f:  # write, then rename: a crash never leaves a half-written file
        json.dump(summary, f, indent=1)
    os.replace(path + ".tmp", path)
    return summary


def run_task(task, a):
    kind, _, _, _, metric = TASK_CFG[task]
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
        data = (train_sents, test_sents, test_gold, to_predict, n_train)
    else:
        train, to_predict, test_gold = {"sa": data_sa, "old": data_old, "nhp": data_nhp, "sts": data_sts}[task]()
        n_train = len(train)
        data = (train, to_predict, test_gold)
    print(f"== {task}: {n_train} train rows, {len(to_predict)} test rows", flush=True)
    a.levels = {}
    if a.restart_margin is not None:  # const+M: the bar of run i is its dev split's single-class level + M
        for i in range(a.runs):
            _, dev = train_test_split(train, test_size=0.2, random_state=777 * i)  # run i's dev split
            y = dev["labels"].tolist()[: a.max_train or None]
            with warnings.catch_warnings():  # classes never predicted: sklearn warns, scores their F1 as 0
                warnings.simplefilter("ignore")
                a.levels[i] = max(float(macro_f1(y, [c] * len(y))) for c in sorted(set(y), key=str))
        print(f"== {task}: restart rule {a.restart_below}: single-class dev levels "
              f"{', '.join(f'{v:.4f}' for v in a.levels.values())}", flush=True)

    runs = resume_runs(task_dir, task, a) if a.resume else []
    summary = None
    if runs:
        print(f"== {task}: --resume: keeping runs 0-{len(runs) - 1} from {task_dir}/results.json", flush=True)
        if a.restart_below is not None:  # the attempts this bar keeps (another bar may have kept others)
            for i, r in enumerate(runs):
                runs[i] = select_attempt(r, metric, a)
                if runs[i].get("attempt", 0) != r.get("attempt", 0):
                    print(f"   run {i}: under bar {bar_of(r, a):.4f} (max {a.max_restarts} restarts) attempt "
                          f"{runs[i].get('attempt', 0)} is kept instead of attempt {r.get('attempt', 0)} (best dev "
                          f"{metric} {runs[i]['best_dev'][metric]:.4f})", flush=True)
        summary = write_results(task_dir, task, metric, runs, a)
    for i in range(a.runs):
        # a new run, or (restart rule) a finished run below the bar: one more attempt on the same split
        while i == len(runs) or needs_restart(runs[i], metric, a):
            prev = runs[i] if i < len(runs) else None
            attempt = prev.get("attempt", 0) + 1 if prev else 0
            manual_seed = MANUAL_SEED + attempt
            if prev:
                print(f"   run {i}: best dev {metric} {prev['best_dev'][metric]:.4f} < {bar_of(prev, a):.4f}: restart "
                      f"{attempt} of {a.max_restarts}, manual_seed {manual_seed}", flush=True)
            summary = run_attempt(task, a, i, attempt, manual_seed, prev, runs, task_dir, data, cuda)

    print(f"== {task}: {metric} mean {summary['mean']:.4f} std {summary['std']:.4f} max {summary['max']:.4f}",
          flush=True)
    return summary


def run_attempt(task, a, i, attempt, manual_seed, prev, runs, task_dir, data, cuda):
    """Train and test run i (attempt `attempt`, 0 = the run itself) and record it in runs and results.json."""
    kind, labels_list, num_labels, _, metric = TASK_CFG[task]
    t0 = time.time()
    extra = {}  # head, its size and its diagnostics (--head only)
    out_dir = os.path.join(task_dir, f"run{i}" if attempt == 0 else f"run{i}_r{attempt}")
    seed = 777 * i  # as the scripts: random_state=model_args.manual_seed * i
    first = i == 0 and attempt == 0

    if kind == "token":
        train_sents, test_sents, test_gold, to_predict, n_train = data
        tr_idx, dev_idx = train_test_split(list(range(n_train)), test_size=0.2, random_state=seed)
        tr = to_word_df([train_sents[j] for j in tr_idx][: a.max_train or None])
        dev = to_word_df([train_sents[j] for j in dev_idx][: a.max_train or None])
        args = make_args(TokenClassificationArgs, task, a.model, out_dir, a, manual_seed)
        model = TokenClassificationModel("auto", a.model, args=args, use_cuda=cuda, trust_remote_code=True)
        check_framing(model.tokenizer, a.model, log=first)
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
        train, to_predict, test_gold = data
        temp_train, temp_eval = train_test_split(train, test_size=0.2, random_state=seed)
        if a.train_rows:  # nested subsets, the same for every head; dev and test stay whole
            temp_train = temp_train.sample(frac=1, random_state=777 * i + 1)[: a.train_rows]
        if a.max_train:
            temp_train, temp_eval = temp_train[: a.max_train], temp_eval[: a.max_train]
        args = make_args(TextClassificationArgs, task, a.model, out_dir, a, manual_seed)
        metrics = (dict(pearson_corr=pearson_corr, spearman_corr=spearman_corr, rmse=rmse) if kind == "reg"
                   else dict(macro_f1=macro_f1, weighted_f1=weighted_f1))
        model = TextClassificationModel("auto", a.model, num_labels=num_labels, args=args, use_cuda=cuda,
                                        trust_remote_code=True)
        check_framing(model.tokenizer, a.model, log=first)
        h = a  # the options of this run's head
        if a.head == "V3auto":
            h, picked = pick_head(a, args, model.model.config.hidden_size, num_labels, temp_train, labels_list)
            extra.update(picked)
            print(f"   run {i}: rho {picked['rho']:.1f}, head {h.head}", flush=True)
        if h.head:
            extra.update(set_head(model, h, num_labels, temp_train, labels_list))
            if first:
                print(f"   head {h.head}: {type(model.model).__name__}, {extra['n_head_params']:,} head parameters"
                      f", head lr {a.head_lr or args.learning_rate}", flush=True)
        if h.head in EM_VARIANTS:
            fitted = model.model.head.out.weight.detach().clone()
        model.train_model(temp_train, eval_df=temp_eval, **metrics)
        del model  # off the GPU before the best checkpoint is loaded
        free_gpu()
        best = TextClassificationModel("auto", args.best_model_dir, num_labels=num_labels, args=args,
                                       use_cuda=cuda, trust_remote_code=True)
        check_framing(best.tokenizer, args.best_model_dir)
        if h.head and h.head != "P":  # the harness reloads its own head class; put the trained one back
            best.model = (EMDualPoolingClassifier if h.head in EM_VARIANTS else
                          DualPoolingClassifier).from_pretrained(args.best_model_dir)
        if h.head in EM_VARIANTS:  # how far training moved the fitted classifier: 0 for a frozen head
            extra["start"]["moved"] = float((best.model.head.out.weight.to(fitted) - fitted).abs().max())
        preds, _ = best.predict(to_predict)
        preds = [p.item() if hasattr(p, "item") else p for p in preds]
        if kind == "reg":
            scores = {"spearman_corr": spearman_corr(test_gold, preds),
                      "pearson_corr": pearson_corr(test_gold, preds), "rmse": float(rmse(test_gold, preds))}
        else:
            scores = {"macro_f1": macro_f1(test_gold, preds), "weighted_f1": weighted_f1(test_gold, preds)}
        dump = {"pred": preds}
        if h.head in VARIANTS:
            extra["diagnostics"], dump["diag"] = diagnose(best, to_predict, preds, kind, labels_list)

    progress = pd.read_csv(os.path.join(out_dir, "training_progress_scores.csv"))
    best_row = progress.loc[progress[metric].idxmax()]
    run = {"run": i, "split_seed": seed, "seed": manual_seed, "attempt": attempt, "dir": os.path.basename(out_dir),
           "test": {k: float(v) for k, v in scores.items()},
           "best_dev": {"step": int(best_row["global_step"]), metric: float(best_row[metric])},
           "minutes": round((time.time() - t0) / 60, 1), **extra}
    if a.restart_below is not None and run["best_dev"][metric] < bar_of(run, a):
        run["failed"] = True
    if prev is None:
        runs.append(run)
    else:  # the attempts this one replaces, oldest first
        prev["failed"] = True  # below the bar (entries made before the rule existed have no flag)
        unused = prev.pop("unused_attempts", [])  # none in practice: select_attempt() keeps the last attempt
        run["failed_attempts"] = prev.pop("failed_attempts", []) + [prev]
        if unused:
            run["unused_attempts"] = unused
        runs[i] = run
    print(f"   run {i}{f' (attempt {attempt})' if attempt else ''}: test {metric} {scores[metric]:.4f} | best dev "
          f"{metric} {run['best_dev'][metric]:.4f} at step {run['best_dev']['step']} | {run['minutes']} min", flush=True)
    if "diagnostics" in extra:
        print("   diagnostics: " + ", ".join(f"{k} {v:.4g}" for k, v in extra["diagnostics"].items()), flush=True)
    with open(os.path.join(out_dir, "test_predictions.json"), "w") as f:
        json.dump(dump, f)
    summary = write_results(task_dir, task, metric, runs, a)  # after every run, so a crash keeps finished runs
    shutil.rmtree(args.best_model_dir, ignore_errors=True)  # 440 MB each; scores and predictions are kept
    shutil.rmtree(args.cache_dir, ignore_errors=True)
    del best
    free_gpu()
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help=f"one of {TASKS} or 'all'")
    ap.add_argument("--model", default=os.path.join(ROOT, "eval/models/helabert_base"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval/outputs"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0, help="smoke test: use only the first N train/dev rows")
    ap.add_argument("--train-rows", type=int, default=0, help="learning curve (sa, old, nhp, sts): train on N random rows of "
                                                              "each run's train part, the same for every head, for --steps steps")
    ap.add_argument("--steps", type=int, default=500, help="with --train-rows: optimisation steps (rounded up to whole epochs)")
    ap.add_argument("--overwrite", action="store_true", help="delete and redo task folders that already hold results")
    ap.add_argument("--resume", action="store_true", help="after a crash: keep the runs a task folder's results.json "
                                                          "lists as finished and go on from the next run; with a larger "
                                                          "--runs also adds runs to a finished folder")
    ap.add_argument("--head", choices=HEADS, help="classification head for sa/old/nhp/sts: P = the harness's (pooler "
                                                  "+ linear), A-J, A0 = dual pooling variants (VARIANTS), V3... = dual "
                                                  "pooling with the closed-form start (EM_VARIANTS), V3auto = V3 or "
                                                  "V3zerob, chosen by the recipe before training (for HelaBERT; with "
                                                  "other encoders use V3)")
    ap.add_argument("--head-lr", type=float, help="peak learning rate of the head's parameters (default: the shared "
                                                  "2e-5); needs --head")
    ap.add_argument("--restart-below", metavar="X | const+M",
                    help="restart rule: redo a run whose best dev score (the task's target metric) is below X, or "
                         "(sa, old, nhp) below const+M = the macro F1 that predicting a single class gets on the "
                         "run's dev split, plus M; on the same dev split with manual_seed 777 + attempt. With "
                         "--resume also finished runs (recorded attempts are reused: the first that reaches the "
                         "bar is kept)")
    ap.add_argument("--max-restarts", type=int, default=3, help="restart rule: at most this many restarts per run")
    a = ap.parse_args()
    if a.max_restarts < 0:
        sys.exit("--max-restarts must be 0 or more")
    tasks = TASKS if a.task == "all" else a.task.split(",")
    a.restart_margin = None  # --restart-below X (a number) or const+M (classification: single-class level + M)
    if a.restart_below is not None:
        m = re.fullmatch(r"const\+(\d+(?:\.\d*)?|\.\d+)", a.restart_below)
        if m:
            a.restart_margin = float(m.group(1))
            if any(TASK_CFG[t][0] != "text" for t in tasks if t in TASK_CFG):
                sys.exit("--restart-below const+M is for the sentence classification tasks (sa, old, nhp) only")
        else:
            try:
                a.restart_below = float(a.restart_below)
            except ValueError:
                sys.exit(f"--restart-below takes a number or const+M, not {a.restart_below!r}")
    if (a.head or a.train_rows) and any(TASK_CFG[t][0] == "token" for t in tasks):
        sys.exit("--head and --train-rows apply to the sentence-level tasks only (sa old nhp sts)")
    if a.head_lr and not a.head:
        sys.exit("--head-lr needs --head")
    if a.resume and a.overwrite:
        sys.exit("--resume and --overwrite exclude each other")
    if not torch.cuda.is_available() and not a.max_train:
        sys.exit("no CUDA GPU visible: refusing to train on the CPU (allowed only for --max-train smoke tests)")
    taken = [d for d in (task_dir_of(a, t) for t in tasks) if os.path.isdir(d) and os.listdir(d)]
    if taken and not (a.overwrite or a.resume):
        sys.exit("not overwriting existing results in:\n  " + "\n  ".join(taken)
                 + "\npass --overwrite to delete and redo them, --resume to finish them, or choose another --out")
    for t in tasks:
        run_task(t, a)


if __name__ == "__main__":
    main()
