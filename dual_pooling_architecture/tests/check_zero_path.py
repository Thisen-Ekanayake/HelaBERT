"""Where a classifier that is trained from zero ends up (ablation_plan.md 8.19): on the ridge path. Encoder frozen, train and dev rows of one dev split, small.
The weights start at zero and the intercept at the best constant prediction (as in V3zerob); --no-intercept: at zero as well (as in V3zero).
  (a) One full-batch Adam step from W = 0 is the sign of the covariances of the features with the label: every feature has one vote.
  (b) How well the votes, the ridge path and the solved head rank the dev rows (STS: Spearman, others: area under the ROC curve, one class against the rest,
      mean over the classes; no threshold is involved).
  (c) After training from zero (AdamW, 6% warm-up, linear decay, dropout 0.1, as in the harness) the outputs on dev rows are compared with the whole ridge path: the
      penalty they are most similar to, next to the one that follows from the recipe,
          lam = kappa n sigma / (sqrt(B) sum_t eta_t),   kappa = 1 (squared loss) or C (cross-entropy), sigma = rms residual in the run, weighted with eta_t.
      Recipes: 5 epochs, 1 epoch, 5 epochs with 5 times the rate, 5 epochs with batches of 8. Inputs: all pooled views of v3 (random queries, as in V3zero), and [CLS].
    python check_zero_path.py TASK [SPLIT] [--no-intercept]        (GPU)
Penalties are given in units of the mean non-zero eigenvalue of ZZ'."""
import os, sys, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, logging; logging.set_verbosity_error()
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier
import run_sinhala_glue as G
P = os.path.join(ROOT, "eval/models/helabert_small_new"); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
args = [x for x in sys.argv[1:] if x != "--no-intercept"]; task, split, intercept = args[0], int(args[1]) if len(args) > 1 else 0, len(args) == len(sys.argv) - 1
RECIPES = {"5 epochs": (5, 1, 32), "1 epoch": (1, 1, 32), "5 epochs, rate x5": (5, 5, 32), "5 epochs, batches of 8": (5, 1, 8)}

df = getattr(G, f"data_{task}")()[0]; pair = "text_a" in df; lab, C = G.TASK_CFG[task][1], G.TASK_CFG[task][2]
texts = (df.text_a.astype(str).tolist(), df.text_b.astype(str).tolist()) if pair else (df.text.astype(str).tolist(),)
ids = tok(*texts, truncation=True, max_length=512)["input_ids"]; y = [lab.index(v) if lab else v for v in df.labels]
tr, dv = train_test_split(list(range(len(y))), test_size=0.2, random_state=777 * split)
torch.manual_seed(777); m = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **EM_VARIANTS["V3rand"]).cuda().eval()
info = m.fit_start([ids[i] for i in tr], [y[i] for i in tr], tok.pad_token_id); H = m.encoder.config.hidden_size


def features(part):
    order, X = sorted(range(len(part)), key=lambda k: len(ids[part[k]])), [None] * len(part)
    for s in range(0, len(order), 16):
        b = order[s:s + 16]; e = tok.pad({"input_ids": [ids[part[k]] for k in b]}, return_tensors="pt").to("cuda")
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16): hid = m.encode(e["input_ids"], e["attention_mask"])
            for k, v in zip(b, (m.head.features(*hid) - m.head.mu) / m.head.sd): X[k] = v.float()
    return torch.stack(X)


solved = m.head.out.weight.detach().T.double(); allt, alld = features(tr), features(dv); n = len(tr); del m; torch.cuda.empty_cache()
yt = torch.tensor([y[i] for i in tr], device="cuda", dtype=torch.float if C == 1 else torch.long); yd = np.array([y[i] for i in dv])
T = yt.double()[:, None] if C == 1 else torch.nn.functional.one_hot(yt, C).double(); R = T - T.mean(0)
centre = lambda z: z if C == 1 else z - z.mean(1, keepdim=True)                                            # only differences between classes count
cos = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()


def score(z):
    z = centre(z).cpu().numpy(); return 100 * float(spearmanr(z[:, 0], yd)[0] if C == 1 else np.mean([roc_auc_score(yd == k, z[:, k]) for k in range(C)]))


def train(Xt, Xd, epochs, rate, B):
    W = torch.nn.Linear(Xt.shape[1], C).cuda(); torch.nn.init.zeros_(W.weight); torch.nn.init.zeros_(W.bias)
    if intercept: W.bias.data.copy_(T.mean(0) if C == 1 else centre(T.mean(0, keepdim=True).log())[0])
    torch.manual_seed(777); g = torch.Generator().manual_seed(777)
    steps, step, moved, resid = epochs * (n // B), 0, 0., 0.
    opt = torch.optim.AdamW(W.parameters(), lr=2e-5 * rate, eps=1e-8, weight_decay=1e-8); sch = get_linear_schedule_with_warmup(opt, int(.06 * steps), steps)
    while step < steps:
        for b in torch.randperm(n, generator=g).cuda().split(B):
            if len(b) < B or step == steps: continue
            z = W(torch.nn.functional.dropout(Xt[b], .1)); t = yt[b]; eta = opt.param_groups[0]["lr"]
            loss = torch.nn.functional.mse_loss(z[:, 0], t) if C == 1 else torch.nn.functional.cross_entropy(z, t); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1
            r = (t[:, None] - z if C == 1 else T[b].float() - z.softmax(1)).detach(); moved += eta; resid += eta * r.square().mean(0).sqrt().mean()
    with torch.no_grad(): return (W(Xd) - W.bias).double(), moved, float(resid) / moved      # without the intercept: the ridge path is compared without it too


print(f"{task} split {split}, intercept {'at the best constant' if intercept else 'at zero'}: {n} rows, chosen penalty of the solved head {info['lam'] / allt.shape[1]:.2f} per input, leverage {info['leverage']:.2f}")
for name, Xt, Xd in ("all views", allt, alld), ("[CLS]", allt[:, :H], alld[:, :H]):
    D = Xt.shape[1]; Z = Xt.double(); mean = Z.mean(0); Z = Z - mean; Zd = Xd.double() - mean; cov = Z.T @ R / n
    w, U = torch.linalg.eigh(Z @ Z.T if D > n else Z.T @ Z); w = w.clamp(min=0); unit = w.sum().item() / int((w > 1e-9 * w[-1]).sum())
    left, right = (Zd @ Z.T @ U, U.T @ R) if D > n else (Zd @ U, U.T @ Z.T @ R)
    grid = [10 ** (k / 20) for k in range(-60, 101)]; path = [centre(left @ (right / (w + p * unit)[:, None])) for p in grid]
    if D == allt.shape[1]:
        W = torch.nn.Linear(D, C).cuda().double(); torch.nn.init.zeros_(W.weight); torch.nn.init.zeros_(W.bias); opt = torch.optim.AdamW(W.parameters(), lr=2e-5, eps=1e-12, weight_decay=0)
        out = W(Z); (torch.nn.functional.mse_loss(out[:, 0], yt.double()) if C == 1 else torch.nn.functional.cross_entropy(out, yt)).backward(); opt.step()
        print(f"  (a) one full-batch Adam step from zero against the sign of the covariances: largest difference {(W.weight.detach().T / 2e-5 - torch.sign(cov)).abs()[cov.abs() > 1e-9].max().item():.1e} of a step")
    s = [score(z) for z in path]; best = int(np.argmax(s))
    print(f"  (b) {name} ({D} inputs), dev x100: votes of equal size {score(Zd @ torch.sign(cov)):.1f}, votes by covariance {score(Zd @ cov):.1f}, best ridge {s[best]:.1f} at penalty {grid[best]:.2g}"
          + (f", solved head {score(Zd @ solved):.1f} at {info['lam'] / unit:.2g}" if D == allt.shape[1] else ""))
    for recipe, (epochs, rate, B) in RECIPES.items():
        z, moved, sigma = train(Xt, Xd, epochs, rate, B); c = [cos(centre(z), p) for p in path]; at = int(np.argmax(c)); lam = max(C, 1) * n * sigma / (B ** .5 * moved) / unit
        print(f"  (c) {name}, {recipe:22s}: dev {score(z):.1f}; like ridge with penalty {grid[at]:.3g} (cosine {c[at]:.3f}), formula {lam:.3g}, ratio {grid[at] / lam:.2f}; residual {sigma:.2f}", flush=True)
