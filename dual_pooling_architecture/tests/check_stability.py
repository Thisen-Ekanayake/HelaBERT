"""How often does the encoder collapse under a head (ablation_plan.md 8.31 to 8.33, 8.35)? The first STEPS steps of runs on a task, with the schedule of the full run, for several heads on
the same dev splits, starts and batches. Collapsed: the last [CLS] states of 100 dev texts have a spread (sd over the texts, mean over the dimensions) below 5% of what it is before training
(until 8.33: below 0.01, which classifies all runs of HelaBERT-base the same way; XLM-R starts with 0.016 where HelaBERT-base has 0.36).
    python check_stability.py MODEL TASK HEADS RUNS OUT.jsonl [STEPS [BUDGET [probe]]]        e.g. helabert_base sts A,V3clsz,V3zerob,V3 10-69 out.jsonl 200
BUDGET: padded tokens per group of a batch (8192; less needs less memory, the gradient is the same up to dropout masks).
probe: at the end a new v3 head is solved on the fine-tuned encoder and scored on dev (is the information still there?).
(GPU; train and dev rows only; run i: split i, seed 1000 + i; runs that are in OUT already are skipped.) Also recorded: the dev score at 38 steps and at the end (with more than
200 steps: at every evaluation step of the benchmark), and how far
the encoder has moved, as the rms change of a weight over the sum of the learning rates (1: every step of Adam went the same way)."""
import argparse, json, math, os, sys, time, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, logging; logging.set_verbosity_error()
import lab
from lab import BATCH, CLIP, EPOCHS, LR, WARMUP, WD, groups, loss_of

model, name, heads, runs, out = sys.argv[1:6]; stop = int(sys.argv[6]) if len(sys.argv) > 6 else 200; budget = int(sys.argv[7]) if len(sys.argv) > 7 else 8192; probe = sys.argv[8:9] == ["probe"]
P = os.path.join(ROOT, "eval/models", model); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True); encoder = AutoModel.from_pretrained(P, add_pooling_layer=False)
batcher, task = lab.Batcher(tok), lab.Task(name, tok, False); lo, hi = map(int, runs.split("-")); done = set()
if os.path.exists(out): done = {(r["head"], r["run"]) for r in map(json.loads, open(out))}


def look(net, ids):
    """The spread of the [CLS] states over the texts; how much the other tokens matter: the variance over the tokens of (state - state when every token sees only itself) over the variance of the
    state, mean over the dimensions (near zero: nothing goes from one token to another; growing: the tokens become alike); the spread of the states over all tokens."""
    net.eval(); C, X, Z = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, 100, 25):
            x, mask, *_ = batcher(ids[s:s + 25]); n = x.shape[1]; keep = mask.bool(); alone = torch.eye(n, dtype=torch.long, device=x.device).expand(len(x), n, n)
            h = net.encoder(x, attention_mask=mask).last_hidden_state.float(); C.append(h[:, 0]); X.append(h[keep]); Z.append(net.encoder(x, attention_mask=alone).last_hidden_state.float()[keep])
    net.train(); return round(torch.cat(C).std(0).mean().item(), 6), round(others_matter(torch.cat(X), torch.cat(Z)), 5), round(torch.cat(X).std(0).mean().item(), 6)


def others_matter(X, Z): return ((X - Z).double().var(0) / X.double().var(0)).mean().item()          # noqa: E704


def one(head, run):
    t0, seed = time.time(), 1000 + run; tr, dv = task.split(run); ids, y = [task.ids[i] for i in dv], task.y[dv]
    net = lab.new_net(encoder, encoder.config.hidden_size, task, head, seed, [task.ids[i] for i in tr], task.y[tr], batcher, argparse.Namespace(budget=budget))
    start = [p.detach().cpu() for p in net.encoder.parameters()]
    def score(): net.eval(); v = round(float(task.score(y, lab.predict(net, ids, batcher, 4 * budget))), 5); net.train(); return v                # noqa: E704
    def moved():
        parts = ((a - b.to(a.device)).square().sum().item() for p, q in zip(net.encoder.parameters(), start) for a, b in zip(p.detach().flatten().split(1 << 24), q.flatten().split(1 << 24)))
        return math.sqrt(sum(parts) / sum(p.numel() for p in start))
    first = look(net, ids); rec = dict(model=model, task=name, head=head, run=run, seed=seed, steps=stop, spread={0: first[0]}, others={0: first[1]}, tokens={0: first[2]}, dev={}, move={})
    if head == "V3": rec["start"] = score()
    lab.seed_all(seed); order = torch.Generator().manual_seed(seed); se = math.ceil(len(tr) / 8) // 4; total = se * EPOCHS; step = 0; way = 0.; net.train()
    evals = {s for s in range(38, stop) if s % 38 == 0 or s % se == 0} if stop > 200 else {38}; looks = {20, 38, 76, 114, stop} | evals; evals = evals | {stop}
    opt = torch.optim.AdamW([{"params": list(net.encoder.parameters()), "lr": LR}, {"params": [p for p in net.head.parameters() if p.requires_grad], "lr": LR * getattr(net.head, "lr_mult", 1.)}],
                            lr=LR, eps=1e-8, weight_decay=WD, fused=True)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(total * WARMUP), total); scaler = torch.amp.GradScaler("cuda")
    while step < stop:
        perm = tr[torch.randperm(len(tr), generator=order).numpy()]
        for s in range(se):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            for g in groups([len(task.ids[i]) for i in idx], budget):
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_of(net(*batcher([task.ids[i] for i in idx[g]])), torch.tensor(task.y[idx[g]], device="cuda"), task, len(idx))
                scaler.scale(loss).backward()
            way += opt.param_groups[0]["lr"]
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step in looks: (rec["spread"][step], rec["others"][step], rec["tokens"][step]), rec["move"][step] = look(net, ids), round(moved() / way, 5)
            if step in evals: rec["dev"][step] = score()
            if step == stop: break
    if probe:
        opt.state.clear(); net.cpu(); torch.cuda.empty_cache()
        new = lab.new_net(net.encoder, encoder.config.hidden_size, task, "V3", seed, [task.ids[i] for i in tr], task.y[tr], batcher, argparse.Namespace(budget=budget)); new.eval()
        rec["probe"] = round(float(task.score(y, lab.predict(new, ids, batcher, 4 * budget))), 5); rec["probe_loo"] = round(new.head.info["loo_loss"], 5); del new; torch.cuda.empty_cache()
    rec["collapsed"] = rec["spread"][stop] < .05 * rec["spread"][0]; rec["min"] = round((time.time() - t0) / 60, 2)
    return rec


for run in range(lo, hi + 1):
    for head in heads.split(","):
        if (head, run) not in done:
            r = one(head, run)
            with open(out, "a") as f: f.write(json.dumps(r) + "\n")
            print(f"{head:8s} run {run} spread {r['spread']} move {r['move']} dev {r['dev']} start {r.get('start')} new head {r.get('probe')} {'COLLAPSED ' if r['collapsed'] else ''}{r['min']} min", flush=True)
