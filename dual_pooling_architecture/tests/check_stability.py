"""How often does the encoder collapse under a head (ablation_plan.md 8.31)? The first STEPS steps of runs on a task, with the schedule of the full run, for several heads on
the same dev splits, starts and batches. Collapsed: the last [CLS] states of 100 dev texts have a spread (sd over the texts, mean over the dimensions) below 0.01 at the end.
    python check_stability.py MODEL TASK HEADS RUNS OUT.jsonl [STEPS]        e.g. helabert_base sts A,V3clsz,V3zerob,V3 10-69 out.jsonl 200
(GPU; train and dev rows only; run i: split i, seed 1000 + i; runs that are in OUT already are skipped.) Also recorded: the dev score at 38 steps and at the end, and how far
the encoder has moved, as the rms change of a weight over the sum of the learning rates (1: every step of Adam went the same way)."""
import argparse, json, math, os, sys, time, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, logging; logging.set_verbosity_error()
import lab
from lab import BATCH, CLIP, EPOCHS, LR, WARMUP, WD, groups, loss_of

model, name, heads, runs, out = sys.argv[1:6]; stop = int(sys.argv[6]) if len(sys.argv) > 6 else 200
P = os.path.join(ROOT, "eval/models", model); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True); encoder = AutoModel.from_pretrained(P, add_pooling_layer=False)
batcher, task = lab.Batcher(tok), lab.Task(name, tok, False); lo, hi = map(int, runs.split("-")); done = set()
if os.path.exists(out): done = {(r["head"], r["run"]) for r in map(json.loads, open(out))}


def spread(net, ids):
    net.eval(); C = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, 100, 25):
            x, mask, *_ = batcher(ids[s:s + 25]); C.append(net.encoder(x, attention_mask=mask).last_hidden_state[:, 0].float())
    net.train(); return round(torch.cat(C).std(0).mean().item(), 5)


def one(head, run):
    t0, seed = time.time(), 1000 + run; tr, dv = task.split(run); ids, y = [task.ids[i] for i in dv], task.y[dv]
    net = lab.new_net(encoder, encoder.config.hidden_size, task, head, seed, [task.ids[i] for i in tr], task.y[tr], batcher, argparse.Namespace(budget=8192))
    start = [p.detach().clone() for p in net.encoder.parameters()]
    def score(): net.eval(); v = round(float(task.score(y, lab.predict(net, ids, batcher, 32768))), 5); net.train(); return v                # noqa: E704
    def moved(): return math.sqrt(sum(((p - q) ** 2).sum().item() for p, q in zip(net.encoder.parameters(), start)) / sum(p.numel() for p in start))   # noqa: E704
    rec = dict(model=model, task=name, head=head, run=run, seed=seed, steps=stop, spread={0: spread(net, ids)}, dev={}, move={})
    lab.seed_all(seed); order = torch.Generator().manual_seed(seed); se = math.ceil(len(tr) / 8) // 4; total = se * EPOCHS; step = 0; way = 0.; net.train()
    opt = torch.optim.AdamW([{"params": list(net.encoder.parameters()), "lr": LR}, {"params": [p for p in net.head.parameters() if p.requires_grad], "lr": LR * getattr(net.head, "lr_mult", 1.)}],
                            lr=LR, eps=1e-8, weight_decay=WD, fused=True)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(total * WARMUP), total); scaler = torch.amp.GradScaler("cuda")
    while step < stop:
        perm = tr[torch.randperm(len(tr), generator=order).numpy()]
        for s in range(se):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            for g in groups([len(task.ids[i]) for i in idx], 8192):
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_of(net(*batcher([task.ids[i] for i in idx[g]])), torch.tensor(task.y[idx[g]], device="cuda"), task, len(idx))
                scaler.scale(loss).backward()
            way += opt.param_groups[0]["lr"]
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step in (20, 38, 76, 114, stop): rec["spread"][step], rec["move"][step] = spread(net, ids), round(moved() / way, 5)
            if step in (38, stop): rec["dev"][step] = score()
            if step == stop: break
    rec["collapsed"] = rec["spread"][stop] < .01; rec["min"] = round((time.time() - t0) / 60, 2)
    return rec


for run in range(lo, hi + 1):
    for head in heads.split(","):
        if (head, run) not in done:
            r = one(head, run)
            with open(out, "a") as f: f.write(json.dumps(r) + "\n")
            print(f"{head:8s} run {run} spread {r['spread']} move {r['move']} dev {r['dev']} {'COLLAPSED ' if r['collapsed'] else ''}{r['min']} min", flush=True)
