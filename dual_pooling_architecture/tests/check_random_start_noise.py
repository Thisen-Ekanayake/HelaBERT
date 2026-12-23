"""Why a wide head does not get rid of a random start (ablation_plan.md 8.19): with more inputs than training rows, training changes W only within the span of the
training rows, so f'(I - P) W_0 stays in the output for a new row f, whatever the learning rate. Encoder frozen, all pooled views of the v3 head, dev split 0.
    python check_random_start_noise.py TASK [SEEDS]        (GPU; train and dev rows only)
Prints the share of a dev row's squared length outside that span, the standard deviation of output(random start) - output(zero start) after training next to the
spread of the target and of the learned output, and the dev score when the random start is scaled down.
Then the same readout for the standard head ([CLS] as it is, not standardised): how far a random classifier spreads the dev rows there."""
import os, sys, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, logging; logging.set_verbosity_error()
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier
import run_sinhala_glue as G
P = os.path.join(ROOT, "eval/models/helabert_small_new"); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
task, seeds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3

df = getattr(G, f"data_{task}")()[0]; pair = "text_a" in df; lab, C = G.TASK_CFG[task][1], G.TASK_CFG[task][2]
texts = (df.text_a.astype(str).tolist(), df.text_b.astype(str).tolist()) if pair else (df.text.astype(str).tolist(),)
ids = tok(*texts, truncation=True, max_length=512)["input_ids"]; y = [lab.index(v) if lab else v for v in df.labels]
tr, dv = train_test_split(list(range(len(y))), test_size=0.2, random_state=0)
torch.manual_seed(777); m = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **EM_VARIANTS["V3rand"]).cuda().eval()
m.fit_start([ids[i] for i in tr], [y[i] for i in tr], tok.pad_token_id)


def features(part, raw_cls=False):
    order, X = sorted(range(len(part)), key=lambda k: len(ids[part[k]])), [None] * len(part)
    for s in range(0, len(order), 16):
        b = order[s:s + 16]; e = tok.pad({"input_ids": [ids[part[k]] for k in b]}, return_tensors="pt").to("cuda")
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16): hid = m.encode(e["input_ids"], e["attention_mask"])
            f = (hid[0][-1] if isinstance(hid[0], (tuple, list)) else hid[0])[:, 0] if raw_cls else (m.head.features(*hid) - m.head.mu) / m.head.sd
            for k, v in zip(b, f): X[k] = v.float()
    return torch.stack(X)


Xt, Xd = features(tr), features(dv); n, D = Xt.shape; T = 5 * (n // 32)
yt = torch.tensor([y[i] for i in tr], device="cuda", dtype=torch.float if C == 1 else torch.long); yd = np.array([y[i] for i in dv])
score = lambda z: 100 * float(spearmanr(z[:, 0], yd)[0] if C == 1 else f1_score(yd, z.argmax(1), average="macro"))
K = (Xt.double() @ Xt.double().T); w, U = torch.linalg.eigh(K); keep = w > 1e-10 * w[-1]                 # the span of the training rows
k = Xd.double() @ Xt.double().T @ U[:, keep] / w[keep].sqrt(); outside = 1 - k.square().sum(1) / Xd.double().square().sum(1)
print(f"{task}: {n} training rows, {D} inputs, span of dimension {int(keep.sum())}; share of a dev row's squared length outside it: mean {outside.mean():.3f} (median {outside.median():.3f})", flush=True)


def train(W0, seed):
    W = torch.nn.Linear(D, C).cuda(); W.weight.data.copy_(W0); torch.nn.init.zeros_(W.bias)
    opt = torch.optim.AdamW(W.parameters(), lr=2e-5, eps=1e-8, weight_decay=1e-8); sch = get_linear_schedule_with_warmup(opt, int(.06 * T), T); g = torch.Generator().manual_seed(seed); torch.manual_seed(seed); step = 0
    while step < T:
        for b in torch.randperm(n, generator=g).split(32):
            if len(b) < 32 or step == T: continue
            z = W(torch.nn.functional.dropout(Xt[b.cuda()], .1)); t = yt[b.cuda()]
            loss = torch.nn.functional.mse_loss(z[:, 0], t) if C == 1 else torch.nn.functional.cross_entropy(z, t); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1
    with torch.no_grad(): return W(Xd).cpu().numpy()


part = (lambda z: z[:, 0]) if C == 1 else (lambda z: z[:, 1] - z[:, 0])                                     # the output, or the margin between two classes
rows, noise, start_sd, learned = {a: [] for a in (1, 1 / 3, .1, .03, 0)}, [], [], []
for seed in range(777, 777 + seeds):
    torch.manual_seed(seed); W0 = torch.nn.Linear(D, C).weight.data.cuda(); zero = train(0 * W0, seed)
    for a in rows:
        z = zero if a == 0 else train(a * W0, seed); rows[a].append(score(z))
        if a == 1: noise.append(np.std(part(z) - part(zero))); start_sd.append(float(np.std(part((Xd @ W0.T).cpu().numpy())))); learned.append(np.std(part(zero)))
s = outside.mean().item() * (1 if C == 1 else 2)
print(f"  spread over dev rows: random readout at the start {np.mean(start_sd):.3f}; what is left of it after training {np.mean(noise):.3f} (outside the span alone, sqrt(s/3): {(s / 3) ** .5:.3f}); learned output from zero {np.mean(learned):.3f}"
      + (f"; target {yd.std():.3f}" if C == 1 else ""))
print("  dev x100 with the random start times " + ", ".join(f"{a:.2f}: {np.mean(v):.1f}" for a, v in rows.items()) + f"  (mean of {seeds} starts)")
c = features(dv, raw_cls=True); sd, mean = [], []
for seed in range(777, 777 + 200):
    torch.manual_seed(seed); z = part((c @ torch.nn.Linear(c.shape[1], C).weight.data.cuda().T).cpu().numpy()); sd.append(z.std()); mean.append(abs(z.mean()))
print(f"  standard head, 200 random starts on [CLS] as it is ({c.shape[1]} inputs, sd of an input over the rows {c.std(0).mean():.3f}): spread over dev rows {np.mean(sd):.3f}, common shift {np.mean(mean):.3f}")
