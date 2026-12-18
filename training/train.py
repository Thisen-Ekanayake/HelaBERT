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
  $PY training/train.py --epochs 20 --epoch-upload gdrive:HelaBERT/checkpoints   # + every epoch's checkpoint to Drive
  $PY training/train.py --masked-head ...     # MLM head only at masked positions (same loss, ~1.85x faster for small)
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import types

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
from transformers import (BertConfig, BertForMaskedLM, Trainer, TrainerCallback, TrainingArguments,  # noqa: E402
                          set_seed)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MLMCollator, PackedWindows, TokenInfo, load_meta  # noqa: E402
from transformers.modeling_outputs import MaskedLMOutput  # noqa: E402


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
    p("--epoch-upload", default="", metavar="REMOTE:PATH",
      help="save a full checkpoint at the end of every epoch and upload it with rclone to REMOTE:PATH/epoch-NN "
           "(e.g. gdrive:HelaBERT/checkpoints); off if empty")
    p("--rclone", default="rclone", help="rclone binary for --epoch-upload")
    p("--wandb-project", default="helabert")
    p("--run-name", default="helabert_base")
    # system
    p("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p("--grad-checkpointing", action="store_true", help="less memory, about 30%% slower")
    p("--compile", action="store_true", help="torch.compile the model")
    p("--masked-head", action="store_true",
      help="run the MLM head (vocab projection) only at masked positions: same loss and gradients, much less compute "
           "for small models; checkpoints stay plain BertForMaskedLM")
    p("--workers", type=int, default=4)
    p("--seed", type=int, default=42)
    p("--resume", nargs="?", const=True, default=None, metavar="CHECKPOINT",
      help="continue from the last checkpoint in --output-dir, or from the given checkpoint dir")
    p("--max-train-windows", type=int, default=0, help="debug: use only the first N train windows")
    p("--skip-test", action="store_true", help="don't evaluate on test.bin at the end")
    return ap.parse_args()


class SyncCheckpoint(TrainerCallback):
    """fsync every checkpoint right after it is saved.

    Without it the files can sit in the page cache for a while: if the machine crashes then, the checkpoint looks
    complete (trainer_state.json exists) but e.g. optimizer.pt is truncated, and resuming from it fails.
    """

    def on_save(self, args, state, control, **kw):
        ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt):
            return
        for path in [os.path.join(ckpt, f) for f in os.listdir(ckpt)] + [ckpt, args.output_dir]:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


class EpochUpload(TrainerCallback):
    """Save a full checkpoint at the end of every epoch and upload it with rclone in the background.

    The checkpoint is copied to <output-dir>/epoch_uploads/epoch-NN first, so the save_total_limit rotation can't
    delete it mid-upload. The copy is removed after a successful upload and kept if the upload fails.
    rclone output goes to <output-dir>/epoch_uploads/upload.log.
    """

    def __init__(self, dest, rclone, output_dir):
        self.dest, self.rclone = dest.rstrip("/"), rclone
        self.stage_dir = os.path.join(output_dir, "epoch_uploads")
        self.log_path = os.path.join(self.stage_dir, "upload.log")
        self.epoch_end, self.procs = False, []
        os.makedirs(self.stage_dir, exist_ok=True)
        # fail now rather than after the first epoch: rclone runs, the remote is reachable, the folder exists
        subprocess.run([rclone, "mkdir", self.dest], check=True)

    def on_epoch_end(self, args, state, control, **kw):
        self.epoch_end = True
        control.should_save = True

    def on_save(self, args, state, control, **kw):
        if not self.epoch_end or not state.is_world_process_zero:
            return
        self.epoch_end = False
        name = f"epoch-{round(state.epoch):02d}"
        src = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        stage = os.path.join(self.stage_dir, name)
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(src, stage)
        cmd = (f'{self.rclone} copy "{stage}" "{self.dest}/{name}" --retries 5 --low-level-retries 20 '
               f'--log-level INFO --log-file "{self.log_path}" && rm -rf "{stage}"')
        # own session, so a Ctrl-C of the training run doesn't kill an upload in progress
        self.procs.append((name, subprocess.Popen(["bash", "-c", cmd], start_new_session=True)))
        print(f"epoch checkpoint {name} (step {state.global_step}) -> uploading to {self.dest}/{name}")

    def wait(self):
        for name, proc in self.procs:
            if proc.poll() is None:
                print(f"waiting for upload of {name} ...")
            status = "done" if proc.wait() == 0 else f"FAILED, local copy kept in {self.stage_dir}/{name}"
            print(f"upload {name}: {status}")


def masked_head_forward(self, input_ids=None, labels=None):
    """BertForMaskedLM.forward with the MLM head applied only where labels != -100 (bound to the model instance).

    Same loss as BertForMaskedLM (mean cross-entropy over the masked positions). Logits are returned only for the
    masked positions, flattened to (n_masked, vocab); masked_head_preds puts the argmax back into (B, L).
    No **kwargs on purpose: Trainer then averages the loss over gradient accumulation as it does for BertForMaskedLM.
    """
    h = self.bert(input_ids).last_hidden_state
    if labels is None:
        return MaskedLMOutput(logits=self.cls(h))
    m = labels != -100
    logits = self.cls(h[m])
    return MaskedLMOutput(loss=torch.nn.functional.cross_entropy(logits.float(), labels[m]), logits=logits)


def masked_head_preds(logits, labels):
    preds = torch.full_like(labels, -100)
    preds[labels != -100] = logits.argmax(-1)
    return preds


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
    if a.masked_head:
        model.forward = types.MethodType(masked_head_forward, model)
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
    uploader = EpochUpload(a.epoch_upload, a.rclone, a.output_dir) if a.epoch_upload else None
    trainer = Trainer(
        model=model, args=args, data_collator=collator, train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=mlm_accuracy,
        preprocess_logits_for_metrics=masked_head_preds if a.masked_head else lambda logits, labels: logits.argmax(-1),
        callbacks=[SyncCheckpoint()] + ([uploader] if uploader else []),
    )

    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "run_args.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(a), "total_steps": total_steps, "warmup_steps": warmup, "seq_len": seq_len,
                   "train_windows": len(train_ds), "tokenizer_md5": tok_md5}, f, indent=1)

    trainer.train(resume_from_checkpoint=a.resume)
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
    if uploader:
        uploader.wait()


if __name__ == "__main__":
    main()
