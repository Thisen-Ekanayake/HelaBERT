#!/usr/bin/env python3
"""Pretrain HelaBERT (BERT-base, MLM only) on the packed 512-token windows.

Follows BERT (Devlin et al. 2019, App. A.2) where it fits a single 8 GB GPU:
  - Adam(W) lr 1e-4, beta1 0.9, beta2 0.999, eps 1e-6, weight decay 0.01, linear warmup then linear decay,
    dropout 0.1, gelu, grad-norm clip 1.0, 15% masking with 80/10/10.
  - Effective batch 256 sequences (per-device batch x grad accumulation), as in the paper.
Differs from BERT, following RoBERTa (Liu et al. 2019): no next-sentence prediction, full 512-token windows for
all steps, dynamic masking, whole-word masking (BERT's later WWM release).

Run with the HelaBERT_Analysis venv (torch, transformers):
  PY=/ml/HelaBERT_Analysis/.venv/bin/python
  $PY training/train.py                       # full run with the defaults
  $PY training/train.py --max-steps 20 --eval-windows 64 --output-dir bert_checkpoints/smoke   # smoke test
  $PY training/train.py --resume              # continue from the last checkpoint in --output-dir
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the HelaBERT_Analysis venv has a broken tensorflow/keras install; keep transformers on PyTorch only
os.environ.setdefault("USE_TF", "0")
try:  # WANDB_API_KEY etc. from <repo>/.env (gitignored)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import BertConfig, BertForMaskedLM, Trainer, TrainingArguments, set_seed  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MLMCollator, PackedWindows, TokenInfo, load_meta  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = lambda *a, **k: ap.add_argument(*a, **k)  # noqa: E731
    p("--config", default=os.path.join(ROOT, "configs/bert_config.json"))
    p("--data-dir", default=os.path.join(ROOT, "data/tokenized_512"))
    p("--tokenizer", default=os.path.join(ROOT, "tokenizer/unigram_32000_1.0_bert.model"))
    p("--output-dir", default=os.path.join(ROOT, "bert_checkpoints/helabert_base"))
    # schedule
    p("--epochs", type=float, default=3.0, help="passes over train.bin (ignored if --max-steps > 0)")
    p("--max-steps", type=int, default=-1)
    p("--batch-size", type=int, default=8, help="per-device micro-batch")
    p("--grad-accum", type=int, default=32, help="effective batch = batch-size x grad-accum (BERT: 256)")
    p("--lr", type=float, default=1e-4)
    p("--warmup-ratio", type=float, default=0.05, help="fraction of optimizer steps used for linear warmup")
    p("--weight-decay", type=float, default=0.01)
    p("--adam-beta1", type=float, default=0.9)
    p("--adam-beta2", type=float, default=0.999)
    p("--adam-eps", type=float, default=1e-6)
    p("--max-grad-norm", type=float, default=1.0)
    # masking
    p("--mlm-prob", type=float, default=0.15)
    p("--whole-word-mask", action=argparse.BooleanOptionalAction, default=True,
      help="mask whole words (pieces from one ▁ to the next); --no-whole-word-mask for per-piece masking")
    # eval / logging / saving
    p("--eval-steps", type=int, default=500)
    p("--eval-windows", type=int, default=0, help="use only the first N val windows (0 = all)")
    p("--save-steps", type=int, default=500)
    p("--save-total-limit", type=int, default=3)
    p("--logging-steps", type=int, default=25)
    p("--wandb", action=argparse.BooleanOptionalAction, default=True,
      help="log to Weights & Biases (needs WANDB_API_KEY, e.g. in .env); --no-wandb to turn off")
    p("--wandb-project", default="helabert")
    p("--run-name", default="helabert_base")
    # system
    p("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p("--grad-checkpointing", action="store_true", help="less memory, about 30%% slower")
    p("--compile", action="store_true", help="torch.compile the model")
    p("--workers", type=int, default=4)
    p("--seed", type=int, default=42)
    p("--resume", action="store_true")
    p("--max-train-windows", type=int, default=0, help="debug: use only the first N train windows")
    p("--skip-test", action="store_true", help="don't evaluate on test.bin at the end")
    return ap.parse_args()


def mlm_accuracy(eval_pred):
    preds, labels = eval_pred
    m = labels != -100
    return {"mlm_accuracy": float((preds[m] == labels[m]).mean())}


def main():
    a = parse_args()
    if a.wandb:
        if not os.environ.get("WANDB_API_KEY"):
            raise SystemExit("--wandb needs WANDB_API_KEY (in the environment or .env), or pass --no-wandb")
        os.environ.setdefault("WANDB_PROJECT", a.wandb_project)
        os.environ.setdefault("WANDB_LOG_MODEL", "false")  # checkpoints stay local
    set_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta = load_meta(a.data_dir)
    seq_len = meta["seq_len"]
    tok_md5 = hashlib.md5(open(a.tokenizer, "rb").read()).hexdigest()
    assert tok_md5 == meta["tokenizer_md5"], "tokenizer differs from the one used to build --data-dir"
    info = TokenInfo(a.tokenizer)

    config = BertConfig.from_json_file(a.config)
    assert config.vocab_size == info.vocab_size, (config.vocab_size, info.vocab_size)
    assert config.pad_token_id == info.pad_id
    assert config.max_position_embeddings >= seq_len
    model = BertForMaskedLM(config)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    p = lambda s: os.path.join(a.data_dir, f"{s}.bin")  # noqa: E731
    train_ds = PackedWindows(p("train"), seq_len, limit=a.max_train_windows or None)
    eval_kw = dict(info=info, fixed_masks=True, mlm_prob=a.mlm_prob, whole_word=a.whole_word_mask)
    val_ds = PackedWindows(p("val"), seq_len, limit=a.eval_windows or None, **eval_kw)
    test_ds = PackedWindows(p("test"), seq_len, **eval_kw)
    collator = MLMCollator(info, a.mlm_prob, a.whole_word_mask)

    steps_per_epoch = len(train_ds) // (a.batch_size * a.grad_accum)
    total_steps = a.max_steps if a.max_steps > 0 else math.ceil(steps_per_epoch * a.epochs)
    warmup = int(a.warmup_ratio * total_steps)
    print(f"train {len(train_ds):,} windows | val {len(val_ds):,} | test {len(test_ds):,}")
    print(f"effective batch {a.batch_size * a.grad_accum} x {seq_len} tokens | {steps_per_epoch:,} steps/epoch | "
          f"{total_steps:,} steps total, {warmup:,} warmup")

    args = TrainingArguments(
        output_dir=a.output_dir, run_name=a.run_name, seed=a.seed,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="linear", warmup_steps=warmup, weight_decay=a.weight_decay,
        adam_beta1=a.adam_beta1, adam_beta2=a.adam_beta2, adam_epsilon=a.adam_eps, max_grad_norm=a.max_grad_norm,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        bf16=a.precision == "bf16", fp16=a.precision == "fp16",
        gradient_checkpointing=a.grad_checkpointing, torch_compile=a.compile,
        eval_strategy="steps", eval_steps=a.eval_steps,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=a.save_total_limit,
        load_best_model_at_end=False,
        logging_strategy="steps", logging_steps=a.logging_steps, logging_first_step=True,
        report_to=["wandb"] if a.wandb else [],
        dataloader_num_workers=a.workers, dataloader_pin_memory=True, dataloader_drop_last=True,
        # not persistent: with it, Trainer reuses the cached val dataloader for evaluate(test_ds)
        dataloader_persistent_workers=False,
        remove_unused_columns=False, prediction_loss_only=False,
    )
    trainer = Trainer(
        model=model, args=args, data_collator=collator, train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=mlm_accuracy, preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(-1),
    )

    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "run_args.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(a), "total_steps": total_steps, "warmup_steps": warmup, "seq_len": seq_len,
                   "train_windows": len(train_ds), "tokenizer_md5": tok_md5}, f, indent=1)

    trainer.train(resume_from_checkpoint=True if a.resume else None)
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")

    final = os.path.join(a.output_dir, "final")
    trainer.save_model(final)
    shutil.copy(a.tokenizer, final)
    shutil.copy(os.path.join(a.data_dir, "meta.json"), os.path.join(final, "data_meta.json"))

    results = {"val": trainer.evaluate(val_ds, metric_key_prefix="val")}
    if not a.skip_test:
        results["test"] = trainer.evaluate(test_ds, metric_key_prefix="test")
    for split, r in results.items():
        r[f"{split}_perplexity"] = float(np.exp(r[f"{split}_loss"]))
    print(json.dumps(results, indent=1))
    with open(os.path.join(final, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
