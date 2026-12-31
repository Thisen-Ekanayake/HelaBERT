#!/usr/bin/env python3
"""Head design lab: the Sinhala-GLUE fine-tuning protocol of eval/run_sinhala_glue.py, made fast, dev scores only.

Same protocol as the harness runs (T1-T3): AdamW (lr 2e-5, eps 1e-8, weight decay 1e-8), linear schedule with 6%
warmup, 5 epochs, batches of 32, gradient clipping at 1.0, fp16 with a gradient scaler, max length 512, dev split i =
train_test_split(test_size=0.2, random_state=777 i), manual_seed 777, dev evaluation every 50 steps (STS: 38) and at
each epoch end, score = the best dev value of the task metric. What differs, none of it part of the protocol:
  - inputs are padded to the longest of their group instead of always to 512, and the 32 examples of a batch are
    grouped by length. The gradient is still the mean over the same 32 examples; only dropout masks differ.
  - the encoder is read from disk once per process, and nothing is saved except one JSON line per run.
  - the test set is not touched unless --test is given (for the final, pre-registered comparison only).

--paper runs the protocol of the paper instead, for its four tasks (category, source, style, sentiment): the settings of its Table 4,
batches of 16, weight decay 0.01 (not on biases and norms), 6% warmup, and five seeds, each with its own stratified 80/20
train/test split of all rows. The model after the last epoch is scored; nothing is selected. The test score after every epoch is
recorded too, to show how large the numbers get if the epoch and the seed are picked by test score (the paper picks only the seed that way,
the epoch on a fifth of the training file). --paper dry does the same inside the training file only, to try things out without touching a
test row. --epochs N trains N epochs instead of those of Table 4.

--retry N repeats a broken run (see broken()) on the same split with seed + 10,000, at most N times, like the harness does; every
attempt is recorded (attempt 0, 1, ...), and the last one counts (ablation_plan.md 8.39).

--dev-out also saves an output for every row that the run holds out for dev, as further test rows (ablation_plan.md 8.47): the rows are cut in two
halves (every other row of the split), and each half is predicted by the checkpoint that was best on the other half. Training does not change.

Usage: python lab.py --model eval/models/helabert_small_new --tasks sa,old --heads A,P --runs 0-4 --out v3/lab.jsonl
Runs already in --out (same model, task, head, run, seed) are skipped, so a killed job can simply be started again.
"""
import argparse
import copy
import ctypes
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (os.path.join(ROOT, "eval"), os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

import run_sinhala_glue as R  # noqa: E402
import dual_pooling_em  # noqa: E402
from dual_pooling_head import _load_encoder, special_token_ids, with_token_types  # noqa: E402
from lab_heads import HEADS, START_MOD, build_head  # noqa: E402
from mixing import MIX_WEIGHTS, calibrated_loss, interpolate  # noqa: E402

hf_logging.set_verbosity_error()
PAPER = {  # the paper's four tasks (single texts): text column, label column, dev evaluation interval
    "category": ("comments", "labels", 25), "source": ("comment", "label", 50),
    "style": ("comments", "labels", 50), "sentiment": ("comment_phrase", "comment_sentiment", 25)}


def paper_task(name):
    """(train frame, test texts, test labels) of a task of the paper, from data/paper-tasks/<name>_{train,test}.csv."""
    x, y, _ = PAPER[name]
    tr, te = (pd.read_csv(os.path.join(ROOT, "data/paper-tasks", f"{name}_{s}.csv"))[[x, y]].dropna()
              .rename(columns={x: "text", y: "labels"}).reset_index(drop=True) for s in ("train", "test"))
    return tr, te["text"].tolist(), te["labels"].tolist()


DATA = {"sa": R.data_sa, "nhp": R.data_nhp, "sts": R.data_sts, "old": R.data_old,
        **{k: (lambda k=k: paper_task(k)) for k in PAPER}}
LR, WD, WARMUP, EPOCHS, BATCH, CLIP = 2e-5, 1e-8, 0.06, 5, 32, 1.0
PAPER_SEEDS, PAPER_HP = (42, 123, 456, 789, 1024), {  # Table 4: learning rate, epochs (base takes the place of the paper's large)
    "helabert_small_new": {"category": (1e-5, 10), "source": (5e-5, 3), "sentiment": (3e-5, 6), "style": (1e-5, 3)},
    "helabert_base": {"category": (3e-5, 3), "source": (5e-5, 3), "sentiment": (5e-6, 10), "style": (1e-5, 3)}}


def solve_bytes(n, D):
    """About the most memory that dual_pooling_em.ridge_loo takes for n rows of D features."""
    return 8 * n * D * (2 + 3 * (D <= n)) + 8 * min(n, D) ** 2 * (4 if D <= n else 6)


def solve_with_room(solve, limit=2e9):
    """ridge_loo on the CPU when it needs more than `limit` bytes. The GPU is shared, and the 19,000 rows of the source task take 6 GB of it for a
    few seconds with small_new and more with base. The algebra is in double precision either way (tests/check_solve_device.py)."""
    def solved(X, y, C, **options):
        if X.is_cuda and solve_bytes(*X.shape) > limit:
            options.setdefault("device", "cpu")                             # wrapped twice (this file is also imported by others): no harm
        return solve(X, y, C, **options)
    return solved


dual_pooling_em.ridge_loo = solve_with_room(dual_pooling_em.ridge_loo)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def give_back():
    """Return freed main memory to the system. The tokenizer leaves 800 MB behind after the long texts of NHP and SA, and the C library keeps them."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):                                       # another C library
        pass


class Task:
    """A task's rows, tokenised once: ids (list of int arrays), labels, and the (seg a, seg b) content masks."""

    def __init__(self, name, tok, with_test=False):
        train, test_x, test_y = DATA[name]()
        self.name, self.reg = name, name == "sts"
        if name in PAPER:
            lab = sorted(train["labels"].unique().tolist())
            self.n_labels, self.metric, self.eval_steps = len(lab), "macro_f1", PAPER[name][2]
        else:
            lab = R.TASK_CFG[name][1]
            self.n_labels, self.metric, self.eval_steps = (R.TASK_CFG[name][k] for k in (2, 4, 3))
        self.pair = "text_a" in train.columns
        texts = ((train["text_a"].astype(str).tolist(), train["text_b"].astype(str).tolist()) if self.pair
                 else (train["text"].astype(str).tolist(),))
        enc = lambda t: [np.array(x) for x in tok(*t, truncation=True, max_length=512)["input_ids"]]  # noqa: E731
        num = lambda ys: np.array([lab.index(v) for v in ys] if lab else list(ys), float if self.reg else int)  # noqa
        self.ids, self.y = enc(texts), num(train["labels"])
        self.test_ids = self.test_y = None
        if with_test:
            self.test_ids = enc(([str(p[0]) for p in test_x], [str(p[1]) for p in test_x]) if self.pair
                                else ([str(t) for t in test_x],))
            self.test_y = num(test_y)
        give_back()

    def split(self, run):
        return train_test_split(np.arange(len(self.ids)), test_size=0.2, random_state=777 * run)

    def score(self, y, out):
        if self.reg:
            v = spearmanr(y, out[:, 0])[0]
            return 0.0 if np.isnan(v) else float(v)
        return float(f1_score(y, out.argmax(1), average="macro"))


def groups(lens, budget):
    """Index groups of similar length (longest first inside a group limit of budget padded tokens)."""
    order, out, cur = np.argsort(lens, kind="stable"), [], []
    for i in order:
        if cur and lens[i] * (len(cur) + 1) > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur]


class Batcher:
    def __init__(self, tok, dev="cuda"):
        self.pad, self.sep, self.dev = tok.pad_token_id, tok.sep_token_id, dev
        self.special = torch.tensor(special_token_ids(tok), device=dev)

    def __call__(self, ids):
        n = (max(len(x) for x in ids) + 7) // 8 * 8
        x = np.full((len(ids), n), self.pad)
        for r, v in enumerate(ids):
            x[r, :len(v)] = v
        lens = torch.tensor([len(v) for v in ids])
        x = torch.from_numpy(x).pin_memory().to(self.dev, non_blocking=True)
        mask = (torch.arange(n)[None] < lens[:, None]).long().to(self.dev, non_blocking=True)
        content = mask.bool() & ~torch.isin(x, self.special)
        seen = torch.cumsum((x == self.sep).int(), 1) - (x == self.sep).int() > 0        # after the first [SEP]
        return x, mask, content & ~seen, content & seen


class Net(torch.nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, x, mask, ma, mb):
        many = self.head.needs_layers
        o = self.encoder(input_ids=x, attention_mask=mask, output_hidden_states=many)
        return self.head(o.hidden_states if many else o.last_hidden_state, ma, mb)


@torch.no_grad()
def predict(net, ids, batcher, budget):
    net.eval()
    out = None
    for g in groups([len(x) for x in ids], budget):
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(*batcher([ids[i] for i in g]))
        z = (z["logits"] if isinstance(z, dict) else z).float().cpu().numpy()
        if out is None:
            out = np.zeros((len(ids), z.shape[1]), np.float32)
        out[g] = z
    return out


def loss_of(z, y, task, n):
    """Sum over the group / n, so the groups of a batch add up to the batch mean. Heads may return extra losses."""
    logits, aux = (z["logits"], z.get("aux", 0.0)) if isinstance(z, dict) else (z, 0.0)
    main = (F.mse_loss(logits.squeeze(-1).float(), y.float(), reduction="sum") if task.reg
            else F.cross_entropy(logits.float(), y, reduction="sum"))
    return (main + (aux(y, task) if callable(aux) else aux)) / n


class Averages:
    """Averages of the weights along the run, scored on dev beside the raw model (--avg).
    uni: uniform over the start and all iterates. poly3: weight ~ t^3, so the early iterates are forgotten (Shamir and Zhang
    2013). half: the mean of the start and the current iterate."""

    def __init__(self, net):
        self.p, self.t = [p for p in net.parameters()], 0
        self.start = [p.detach().clone() for p in self.p]
        self.uni, self.poly3 = ([x.clone() for x in self.start] for _ in range(2))
        self.curves = {"uni": [], "poly3": [], "half": []}

    @torch.no_grad()
    def update(self):
        self.t += 1
        torch._foreach_lerp_(self.uni, self.p, 1 / (self.t + 1))
        torch._foreach_lerp_(self.poly3, self.p, 4 / (self.t + 3))

    @torch.no_grad()
    def evaluate(self, step, score):
        raw = [p.detach().clone() for p in self.p]
        for name, curve in self.curves.items():
            torch._foreach_copy_(self.p, torch._foreach_lerp(self.start, raw, 0.5) if name == "half" else getattr(self, name))
            curve.append((step, round(score(), 5)))
        torch._foreach_copy_(self.p, raw)

    def report(self):
        return {k: {"best": max(v for _, v in c), "step": max(c, key=lambda x: x[1])[0], "last": c[-1][1], "curve": c}
                for k, c in self.curves.items()}


def set_intercept(net, ids, y, batcher, budget, scale=None):
    """Multiplies the weights of the last linear layer by scale (if given; ablation_plan.md 8.25), then moves the last bias of a regression head so that the mean
    output on (up to 1,024) train rows is the mean target. A bias moves by less than 0.01 in a run, so a trained head otherwise starts, and its encoder has to
    begin, with an offset as large as the mean of the target (8.20). For classes only if the weights are zero: the centred log class shares."""
    last = [m for m in net.head.modules() if isinstance(m, torch.nn.Linear)][-1]
    if scale is not None:
        with torch.no_grad():
            last.weight *= scale
    if last.out_features > 1 and last.weight.any():
        raise ValueError("+b is for regression heads and for heads that start at zero")
    with torch.no_grad():
        if last.out_features > 1:
            share = torch.bincount(torch.as_tensor(np.asarray(y)), minlength=last.out_features).clamp(min=1).double().log()
            last.bias.copy_(share - share.mean())
        else:
            last.bias += float(np.mean(y)) - float(predict(net, ids[:1024], batcher, budget).mean())


def on_gpu(encoder):
    """A copy of the encoder on the GPU, made there directly: a copy in main memory first would take room for all weights a second time (info-XLM-Large: 2.2 GB)."""
    new = {id(p): torch.nn.Parameter(p.detach().to("cuda", copy=True), requires_grad=p.requires_grad) for p in encoder.parameters()}
    return copy.deepcopy(encoder, {**new, **{id(b): b.detach().to("cuda", copy=True) for b in encoder.buffers()}})


def gpu_has_room(net, spare=1e9):
    """Has the GPU room for a second copy of all weights, and `spare` bytes left after that for whoever else needs it?"""
    return torch.cuda.mem_get_info()[0] > sum(t.nbytes for t in net.state_dict().values()) + spare


def new_net(encoder0, H, task, head_name, seed, ids, y, batcher, a):
    """The network before training: a copy of the encoder and a new head from this seed; a head with a closed-form start is solved
    on these rows. Solving needs up to 2 GB for a moment and the GPU is shared: without memory, wait and do all of it again."""
    for left in range(R.SOLVE_TRIES - 1, -1, -1):
        seed_all(seed)
        try:
            net = Net(on_gpu(encoder0), build_head(head_name, H, task.n_labels, task.pair, encoder0.config)).cuda()
            if getattr(net.head, "warm", False):
                net.head.warm_start(net, ids, y, batcher, task, a.budget * 2)
            for mod, x in START_MOD.findall(head_name):                     # b: intercept; z: last layer from zero; s0.1: last layer's start times 0.1
                set_intercept(net, ids, y, batcher, a.budget * 4, {"b": None, "z": 0.}[mod] if mod != "s" else float(x))
            return net
        except RuntimeError as e:
            if not left or not (isinstance(e, torch.cuda.OutOfMemoryError) or "cusolver" in str(e)):
                raise
        net = None
        R.free_gpu()
        print(f"no GPU memory to solve the head, waiting {R.SOLVE_WAIT} s", flush=True)
        time.sleep(R.SOLVE_WAIT)


def train_run(encoder0, H, tok, task, head_name, run, seed, a):
    t0 = time.time()
    tr, dv = task.split(run)
    name, n_train, fixed_steps, head_label = task.name, getattr(a, "n", 0), getattr(a, "steps", 0), head_name
    if n_train:                                                             # nested subsets, the same for every head
        tr = np.random.RandomState(777 * run + 1).permutation(tr)[:n_train]
        name += f":{n_train}"
    batcher = Batcher(tok)
    torch.cuda.reset_peak_memory_stats()
    net = new_net(encoder0, H, task, head_name, seed, [task.ids[i] for i in tr], task.y[tr], batcher, a)                  # train part only
    start_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    start = {k: p.detach().clone() for k, p in net.head.named_parameters() if p.dim() == 2}
    seed_all(seed)
    order = torch.Generator().manual_seed(seed)                            # the same batches for every head
    batch = getattr(a, "batch", 0) or BATCH
    steps_epoch = math.ceil(len(tr) / 8) // (batch // 8)                   # as the harness counts (8 x 4)
    epochs = math.ceil(fixed_steps / steps_epoch) if fixed_steps else EPOCHS
    total = steps_epoch * epochs
    if fixed_steps:
        name += f"s{fixed_steps}"
    eval_steps = task.eval_steps * BATCH // batch                          # dev is scored after as many examples as with 32
    if batch != BATCH:
        name += f":b{batch}"
    lr = getattr(a, "lr", 0) or LR
    if lr != LR:
        name += f":lr{lr:g}"
    if getattr(a, "refit", ""):
        head_label = f"{head_name}+r{a.refit.replace(',', '')}"
    head_lr = lr * getattr(net.head, "lr_mult", 1.0)
    opt = torch.optim.AdamW([{"params": list(net.encoder.parameters()), "lr": lr},
                             {"params": list(net.head.parameters()), "lr": head_lr}], lr=lr, eps=1e-8,
                            weight_decay=WD, fused=True)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(total * WARMUP), total)
    scaler = torch.amp.GradScaler("cuda")
    dev_ids, dev_y = [task.ids[i] for i in dv], task.y[dv]
    avg, dev_logits = Averages(net) if getattr(a, "avg", False) else None, []
    mix = getattr(a, "mix", False)
    start_state = {k: v.detach().clone() for k, v in net.state_dict().items()} if mix else None
    best, best_step, best_state, curve, step = None, 0, None, [], 0
    half, cross = np.arange(len(dv)) % 2 if getattr(a, "dev_out", False) else None, {}

    def evaluate(epoch_end=False):
        nonlocal best, best_step, best_state
        z = predict(net, dev_ids, batcher, a.budget * 4)
        v = task.score(dev_y, z)
        for k in (0, 1) if half is not None else ():                        # --dev-out: chosen on half k, outputs for the other half
            u = task.score(dev_y[half == k], z[half == k])
            if k not in cross or u > cross[k][0]:
                cross[k] = u, step, z[half != k]
        if avg or mix:
            dev_logits.append((step, z))
        curve.append((step, round(v, 5)))
        if best is None or v > best:
            best, best_step = v, step
            if (a.test or mix) and best_state is None:
                away = getattr(a, "best_on_cpu", False) and not gpu_has_room(net)
                best_state = {k: t.detach().to("cpu" if away else t.device, copy=True) for k, t in net.state_dict().items()}
            elif a.test or mix:                                             # into the same tensors: a new copy beside the old one takes twice the memory
                for k, t in net.state_dict().items():
                    best_state[k].copy_(t)
        if avg and step and (epoch_end or a.avg == "all"):
            avg.evaluate(step, lambda: task.score(dev_y, predict(net, dev_ids, batcher, a.budget * 4)))
        net.train()
        return z

    if a.eval0 or a.start_only:
        z0 = evaluate()
        if a.start_only:                                                    # the closed-form start alone, no training
            sub = tr[:1024]
            z = torch.tensor(predict(net, [task.ids[i] for i in sub], batcher, a.budget * 4))
            yt = torch.tensor(task.y[sub])
            loss = lambda z, y: (F.mse_loss(z[:, 0], y.float()) if task.reg else F.cross_entropy(z, y)).item()      # noqa: E731
            net.head.info.update(train_loss=loss(z, yt), dev_loss=loss(torch.tensor(z0), torch.tensor(dev_y)))
            return {"model": a.model_name, "task": name, "head": head_name, "run": run, "seed": seed, "dev": best,
                    "step": 0, "last": best, "curve": curve, "steps": 0, "min": round((time.time() - t0) / 60, 2),
                    "head_params": sum(p.numel() for p in net.head.parameters()), "head_info": net.head.report(), "start_gb": start_gb}
        best = None
        cross.clear()
    net.train()
    refits = {int(e) for e in getattr(a, "refit", "").split(",") if e} if getattr(net.head, "warm", False) else set()
    refitted = []
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), generator=order).numpy()]
        for s in range(steps_epoch):
            idx = perm[s * batch:(s + 1) * batch]
            for g in groups([len(task.ids[i]) for i in idx], a.budget):
                y = torch.tensor(task.y[idx[g]], device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    z = net(*batcher([task.ids[i] for i in idx[g]]))
                    loss = loss_of(z, y, task, len(idx))
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if avg:
                avg.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % eval_steps == 0:
                evaluate()
        if not getattr(a, "eval_steps_only", False) or ep + 1 == epochs:
            evaluate(epoch_end=True)                                        # as the harness does
        if ep + 1 in refits:                                                # --refit: solve the head again on the features as they are now
            net.head.warm_start(net, [task.ids[i] for i in tr], task.y[tr], batcher, task, a.budget * 2)
            for p in net.head.parameters():
                opt.state.pop(p, None)
            before = curve[-1][1]
            evaluate()
            refitted.append((ep + 1, before, curve[-1][1]))
    rec = {"model": a.model_name, "task": name, "head": head_label, "run": run, "seed": seed, "dev": best,
           "step": best_step, "last": curve[-1][1], "curve": curve, "steps": total,
           "head_params": sum(p.numel() for p in net.head.parameters()), "min": round((time.time() - t0) / 60, 2),
           "start_gb": start_gb, **({"refit": refitted} if refitted else {})}
    # how far each head matrix moved from its start: [cosine with the start, largest change of an entry, rms of the start]
    rec["head_move"] = {k: [round(v, 6) for v in (F.cosine_similarity(p.flatten(), start[k].flatten(), dim=0).item(),
                                                  (p - start[k]).abs().max().item(), start[k].square().mean().sqrt().item())]
                        for k, p in net.head.named_parameters() if k in start}
    if hasattr(net.head, "report"):
        rec["head_info"] = net.head.report()
    if avg:
        rec["avg"] = avg.report()
    if cross:
        out = np.empty((len(dv), cross[0][2].shape[1]))
        for k in (0, 1):
            out[half != k] = cross[k][2]
        rec["dev_out"], rec["dev_out_steps"] = out.round(5).tolist(), [cross[k][1] for k in (0, 1)]

    def test():
        out = predict(net, task.test_ids, batcher, a.budget * 4)
        return {"test": task.score(task.test_y, out), "test_out": out.round(5).tolist()}
    if a.test:
        net.load_state_dict(best_state)
        rec.update(test())
    if mix:                                                                 # the mixture of the lowest calibrated dev loss
        tried, mixed = [], []
        for w in MIX_WEIGHTS:
            net.load_state_dict(interpolate(start_state, best_state, w))
            z = predict(net, dev_ids, batcher, a.budget * 4)
            tried.append({"weight": w, "loss": calibrated_loss(dev_y, z), "dev": round(task.score(dev_y, z), 5)})
            mixed.append(z)
        w = min(tried, key=lambda x: x["loss"])["weight"]
        net.load_state_dict(interpolate(start_state, best_state, w))
        rec["mix"] = {"weight": w, "dev": tried, **(test() if a.test else {})}
    if avg or mix:                                                          # dev outputs, for mix_report.py
        folder = os.path.join(os.path.dirname(os.path.abspath(a.out)), "logits")
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, f"{a.model_name}_{name.replace(':', '-')}_{head_name}_{run}_{seed}.npz"), y=dev_y,
                            steps=[s for s, _ in dev_logits], logits=np.stack([z for _, z in dev_logits]).astype(np.float32),
                            **({"mix_weights": MIX_WEIGHTS, "mix_logits": np.stack(mixed).astype(np.float32)} if mix else {}))
    if getattr(a, "keep_net", False):                                       # for probes: the final model
        rec["net"] = net
    del net, opt, best_state, start_state
    torch.cuda.empty_cache()
    return rec


def broken(rec, task, run):
    """A run that --retry repeats: best dev score below the bar of the harness (STS 0.4, elsewhere the best single class + 0.01) or, on STS, a last dev
    score below 0.2 (the encoder collapsed). Written so that nan counts as broken."""
    if task.reg:
        return not (rec["dev"] >= 0.4 and rec["last"] >= 0.2)
    y = task.y[task.split(run)[1]]
    return not rec["dev"] >= max(f1_score(y, np.full_like(y, c), average="macro", zero_division=0) for c in np.unique(y)) + 0.01


def paper_name(task, a):
    return f"{task}:paper" + (f"-e{a.epochs}" if a.epochs else "") + ("-dry" if a.paper == "dry" else "")


def paper_run(encoder0, H, tok, task, head_name, run, a):
    """One run of --paper (see the module docstring)."""
    t0, seed, (lr, epochs), batch = time.time(), PAPER_SEEDS[run], PAPER_HP[a.model_name][task.name], 16
    epochs = a.epochs or epochs
    ids, y = task.ids, task.y
    if a.paper != "dry":
        ids, y = ids + task.test_ids, np.concatenate([y, task.test_y])
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
    batcher, te_ids, curve = Batcher(tok), [ids[i] for i in te], []
    net = new_net(encoder0, H, task, head_name, seed, [ids[i] for i in tr], y[tr], batcher, a)                            # train part only
    if getattr(net.head, "warm", False):
        curve.append((0, round(task.score(y[te], predict(net, te_ids, batcher, a.budget * 4)), 5)))
    seed_all(seed)
    order, steps_epoch = torch.Generator().manual_seed(seed), math.ceil(len(tr) / batch)
    total, step = steps_epoch * epochs, 0
    plain = {n for n, m in net.named_modules() if isinstance(m, torch.nn.LayerNorm)}
    no_decay = lambda n: n.endswith("bias") or n.rpartition(".")[0] in plain                                     # noqa: E731
    head_lr = lr * getattr(net.head, "lr_mult", 1.0)
    opt = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if (no_decay(n), n.startswith("head.")) == (flat, head)],
                              "weight_decay": wd, "lr": head_lr if head else lr}
                             for flat, wd in ((False, 0.01), (True, 0.0)) for head in (False, True)], lr=lr, eps=1e-8, fused=True)
    sched, scaler = get_linear_schedule_with_warmup(opt, math.ceil(total * WARMUP), total), torch.amp.GradScaler("cuda")
    for _ in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=order).numpy()]
        for s in range(steps_epoch):
            idx = perm[s * batch:(s + 1) * batch]
            for g in groups([len(ids[i]) for i in idx], a.budget):
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_of(net(*batcher([ids[i] for i in idx[g]])), torch.tensor(y[idx[g]], device="cuda"), task, len(idx))
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        out = predict(net, te_ids, batcher, a.budget * 4)
        curve.append((step, round(task.score(y[te], out), 5)))
    rec = {"model": a.model_name, "task": paper_name(task.name, a), "head": head_name, "run": run,
           "seed": seed, "last": curve[-1][1], "curve": curve, "steps": total, "lr": lr, "epochs": epochs, "n_train": len(tr),
           "n_test": len(te), "head_params": sum(p.numel() for p in net.head.parameters()), "min": round((time.time() - t0) / 60, 2),
           "head_info": net.head.report() if hasattr(net.head, "report") else {}, "pred": out.argmax(1).tolist(), "gold": y[te].tolist()}
    del net, opt
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="sa,old,nhp,sts")
    ap.add_argument("--heads", required=True, help=f"comma list of: {' '.join(HEADS)}")
    ap.add_argument("--runs", default="0-4", help="dev splits, e.g. 0-4 or 0,2")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--seed-by-run", action="store_true", help="seed + run instead of the same seed, and so the same random start, for all runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=8192, help="padded tokens per training group")
    ap.add_argument("--eval0", action="store_true", help="also score dev before training (recorded in the curve)")
    ap.add_argument("--start-only", action="store_true", help="score the closed-form start on dev and do not train")
    ap.add_argument("--avg", nargs="?", const="all", choices=["all", "epoch"], help="also score averages of the weights along "
                    "the run (recorded as avg), at every dev evaluation or only at the end of an epoch")
    ap.add_argument("--mix", action="store_true", help="also score the mixture of the start and the best checkpoint")
    ap.add_argument("--n-train", default="0", help="learning curve: train on the first N rows of a random order (comma list)")
    ap.add_argument("--steps", type=int, default=0, help="at least this many steps instead of 5 epochs")
    ap.add_argument("--eval-steps-only", action="store_true", help="score dev every 50 steps (STS: 38) and at the end, not after every epoch (few rows: 7 steps)")
    ap.add_argument("--lr", type=float, default=0, help="peak learning rate of the whole model instead of 2e-5 (not with --paper)")
    ap.add_argument("--batch", type=int, default=BATCH, choices=[8, 16, 32], help="examples per step (not with --paper); the scripts of the benchmark use 8")
    ap.add_argument("--refit", default="", help="solve heads with a closed-form start again after these epochs, e.g. 1 or 1,2")
    ap.add_argument("--paper", nargs="?", const="test", choices=["test", "dry"], help="the paper's protocol for its four tasks")
    ap.add_argument("--epochs", type=int, default=0, help="with --paper: this many epochs instead of those of Table 4")
    ap.add_argument("--test", action="store_true", help="final comparison only: also score the test set")
    ap.add_argument("--retry", type=int, default=0, help="repeat a broken run with seed + 10,000, at most this many times (not with --paper)")
    ap.add_argument("--best-on-cpu", action="store_true", help="keep the best weights in main memory if the GPU has no room for them, for large encoders; the scores are the same")
    ap.add_argument("--dev-out", action="store_true", help="also save outputs for the rows held out for dev, each half from the checkpoint that was best on the other half")
    ap.add_argument("--known", nargs="*", default=[], help="other files whose runs count as done: only what they lack is run, and with --retry their broken runs are repeated")
    a = ap.parse_args()
    a.model_name = os.path.basename(os.path.normpath(a.model))
    runs = [r for part in a.runs.split(",") for r in
            (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]
    path = os.path.join(ROOT, a.model)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    R.check_framing(tok, path)
    encoder0 = with_token_types(_load_encoder(path), tok)
    done = {}
    for name in [*a.known, *([a.out] if os.path.isfile(a.out) else [])]:
        with open(name) as f:
            done.update({tuple(r[k] for k in ("model", "task", "head", "run", "seed")): {k: r.get(k) for k in ("dev", "last")} for r in map(json.loads, f)
                         if name == a.out or not a.test or "test" in r})
    if a.paper:
        for t in a.tasks.split(","):
            task, name = Task(t, tok, a.paper == "test"), paper_name(t, a)
            for run in runs:
                for h in a.heads.split(","):
                    if (a.model_name, name, h, run, PAPER_SEEDS[run]) in done:
                        continue
                    rec = paper_run(encoder0, encoder0.config.hidden_size, tok, task, h, run, a)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"{name} {h:12s} run {run} last {100 * rec['last']:.2f} epochs " + " ".join(f"{100 * v:.2f}" for _, v in rec["curve"])
                          + f" head {rec['head_params']:,} n {rec['n_train']}/{rec['n_test']} {rec['min']} min", flush=True)
        return
    for t, n in ((t, int(n)) for t in a.tasks.split(",") for n in a.n_train.split(",")):
        task = Task(t, tok, a.test)
        a.n, t = n, (t + (f":{n}" if n else "") + (f"s{a.steps}" if a.steps else "") + (f":b{a.batch}" if a.batch != BATCH else "")
                     + (f":lr{a.lr:g}" if a.lr not in (0, LR) else ""))
        for run in runs:
            seed = a.seed + run * a.seed_by_run
            for h, attempt in ((h, k) for h in a.heads.split(",") for k in range(a.retry + 1)):
                if attempt and not broken(rec, task, run):                       # noqa: F821 (rec: the attempt before this one)
                    continue
                key = (a.model_name, t, h + (f"+r{a.refit.replace(',', '')}" if a.refit else ""), run, seed + 10000 * attempt)
                if key in done:
                    rec = done[key]
                    continue
                rec = train_run(encoder0, encoder0.config.hidden_size, tok, task, h, run, key[-1], a)
                rec.update({"attempt": attempt} if a.retry else {})
                with open(a.out, "a") as f:                                  # one line per run, flushed at once
                    f.write(json.dumps(rec) + "\n")
                print(f"{t} {h:12s} run {run}{f' attempt {attempt}' if attempt else ''} dev {100 * rec['dev']:.2f} @ {rec['step']}/{rec['steps']}"
                      + (f" start {100 * rec['curve'][0][1]:.2f}" if a.eval0 else "")
                      + "".join(f" refit after epoch {e}: {100 * b:.2f} -> {100 * c:.2f}" for e, b, c in rec.get("refit", []))
                      + "".join(f" {k} {100 * v['best']:.2f}" for k, v in rec.get("avg", {}).items())
                      + (f" mix w={rec['mix']['weight']} " + " ".join(f"{100 * x['dev']:.2f}" for x in rec["mix"]["dev"])
                         if "mix" in rec else "")
                      + f" head {rec['head_params']:,} {rec['min']} min", flush=True)


if __name__ == "__main__":
    main()
