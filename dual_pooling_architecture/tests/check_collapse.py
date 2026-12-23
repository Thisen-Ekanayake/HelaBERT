"""What collapses in a collapsed run (ablation_plan.md 8.29)? One run of the lab protocol is trained and followed over 200 dev rows: how much do the final states differ
between the texts, for the [CLS] state and for the mean state of the content tokens? At the end the same for every layer, and where [CLS] looks; for v3's architecture
on pairs also the dev score when only the token comparisons on the word embeddings vary, or everything but them (a switched-off input stays at one value).
    python check_collapse.py MODEL TASK HEAD RUN SEED [STEPS]        (GPU; train and dev rows only; the schedule is always that of the full run)
Spread = standard deviation over the texts, averaged over the dimensions."""
import argparse, math, os, sys, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, logging; logging.set_verbosity_error()
import lab
from lab import BATCH, CLIP, EPOCHS, LR, WARMUP, WD, groups, loss_of

model, name, head, run, seed = *sys.argv[1:4], int(sys.argv[4]), int(sys.argv[5])
stop = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 9
P = os.path.join(ROOT, "eval/models", model); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
enc = AutoModel.from_pretrained(P, add_pooling_layer=False); batcher = lab.Batcher(tok); task = lab.Task(name, tok, False); tr, dv = task.split(run)
net = lab.new_net(enc, enc.config.hidden_size, task, head, seed, [task.ids[i] for i in tr], task.y[tr], batcher, argparse.Namespace(budget=8192))
rows = [task.ids[i] for i in dv[:200]]; y = task.y[dv]; spread = lambda X: X.std(0).mean().item()                              # noqa: E731


def states(encoder, **more):
    """Per layer (or only the last): [CLS] states and content means of the 200 rows, and the attention of [CLS] to itself, to [SEP] and to the content."""
    C, M, A = [], [], []
    with torch.no_grad():
        for s in range(0, len(rows), 25):
            x, mask, *_ = batcher(rows[s:s + 25]); keep = (mask.bool() & ~torch.isin(x, batcher.special)).float()
            o = encoder(x, attention_mask=mask, **more); H = torch.stack(o.hidden_states if more else [o.last_hidden_state]).float()
            C.append(H[:, :, 0]); M.append((H * keep[None, :, :, None]).sum(2) / keep.sum(1).clamp(min=1)[None, :, None])
            if more:
                a = torch.stack(o.attentions).float().mean(2)[:, :, 0]                          # layer x row x token, mean over the attention heads
                A.append(torch.stack([a[:, :, 0], (a * (x == tok.sep_token_id)).sum(2), (a * keep).sum(2)], -1))
    return torch.cat(C, 1), torch.cat(M, 1), torch.cat(A, 1).mean(1) if more else None


def look(step, loss=float("nan")):
    net.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        C, M, _ = states(net.encoder)
    n = torch.nn.functional.normalize(C[-1], dim=1); cos = ((n @ n.T).sum() - len(n)) / (len(n) * (len(n) - 1))
    z = lab.predict(net, [task.ids[i] for i in dv], batcher, 8192); net.train()
    print(f"step {step:3d}  loss {loss:.4f}  spread of [CLS] {spread(C[-1]):.4f} (mean cosine {cos:.4f}), of the token means {spread(M[-1]):.4f}, of the outputs {z.std(0).mean():.4f}  dev {100 * task.score(y, z):.1f}", flush=True)


def layers(encoder, text):
    e = AutoModel.from_pretrained(P, add_pooling_layer=False, attn_implementation="eager").cuda().eval(); e.load_state_dict(encoder.state_dict())
    C, M, A = states(e, output_hidden_states=True, output_attentions=True)
    print(f"{text}: layer | spread of [CLS] | of the token means | attention of [CLS] to itself, [SEP], content")
    for l in range(len(C)):
        print(f"  {l:2d} | {spread(C[l]):.4f} | {spread(M[l]):.4f} | " + ("-" if l == 0 else " ".join(f"{v:.2f}" for v in A[l - 1])))


def parts(h):
    """Dev score with a part of the inputs of v3's classifier switched off."""
    S = 2 if h.pair else 1; emb = [j >= S * len(h.tok) and h.rel[(j - S * len(h.tok)) // S] == 0. for j in range(len(h.dims))]
    on = [torch.zeros(h.n_cls)] + [torch.full((d,), float(e)) for d, e in zip(h.dims, emb)] + [torch.full((h.K * h.dims[int(j)],), float(emb[int(j)])) for j in h.query]
    on = torch.cat(on).cuda(); score = {}
    for what, mask in (("everything", on * 0 + 1), ("only the comparisons on the embeddings", on), ("everything but them", 1 - on)):
        hook = h.out.register_forward_pre_hook(lambda m, x: (x[0] * mask,)); score[what] = 100 * task.score(y, lab.predict(net, [task.ids[i] for i in dv], batcher, 8192)); hook.remove()
    print("dev score with " + ", ".join(f"{k}: {v:.1f}" for k, v in score.items()))


print(f"== {model} {name} {head}, split {run}, seed {seed}", flush=True)
layers(net.encoder, "before fine-tuning"); look(0)
lab.seed_all(seed); order = torch.Generator().manual_seed(seed); se = math.ceil(len(tr) / 8) // 4; total = se * EPOCHS; stop = min(stop, total); step = 0; net.train()
opt = torch.optim.AdamW([{"params": list(net.encoder.parameters()), "lr": LR}, {"params": [p for p in net.head.parameters() if p.requires_grad], "lr": LR * getattr(net.head, "lr_mult", 1.)}],
                        lr=LR, eps=1e-8, weight_decay=WD, fused=True)
sched = get_linear_schedule_with_warmup(opt, math.ceil(total * WARMUP), total); scaler = torch.amp.GradScaler("cuda")
while step < stop:
    perm = tr[torch.randperm(len(tr), generator=order).numpy()]
    for s in range(se):
        idx, tot = perm[s * BATCH:(s + 1) * BATCH], 0.
        for g in groups([len(task.ids[i]) for i in idx], 8192):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_of(net(*batcher([task.ids[i] for i in idx[g]])), torch.tensor(task.y[idx[g]], device="cuda"), task, len(idx))
            scaler.scale(loss).backward(); tot += loss.item()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step in (10, 20, 30, 34, 38, 42, 46, 50, 60, 76, 100, 200, 300, 400, 500) or step == stop: look(step, tot)
        if step == stop: break
layers(net.encoder, f"after step {step}")
if getattr(net.head, "pair", False) and 0. in getattr(net.head, "rel", ()):
    parts(net.head)
