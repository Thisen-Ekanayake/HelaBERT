"""Heads that start at zero (A0, V3zero, V3zerob, V3clsz; ablation_plan.md 8.19, 8.20, 8.23). (1) The start: the same logits for every row (0, for the last two the best constant prediction),
no gradient for the encoder and the queries, one for the classifier; one AdamW step then moves every entry of the classifier by the learning rate; saving and loading. (2) --frozen TASK (GPU): what the head alone
learns at the benchmark's learning rate while the encoder stays as pre-trained: from a random start, from zero, and solved. Train and dev rows of split 0 only.
--rates 1,2,5: the same with the head's learning rate times these numbers (all views only)."""
import os, sys, tempfile, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch; torch.set_num_threads(8)
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, logging; logging.set_verbosity_error()
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier, ridge_loo, standardise
from dual_pooling_head import VARIANTS, DualPoolingClassifier
import run_sinhala_glue as G
P = os.path.join(ROOT, "eval/models/helabert_small_new"); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)


def rows(task, n=None, longest=96):
    df = getattr(G, f"data_{task}")()[0]; df = df.iloc[:n] if n else df; pair = "text_a" in df; lab, C = G.TASK_CFG[task][1], G.TASK_CFG[task][2]
    texts = (df.text_a.astype(str).tolist(), df.text_b.astype(str).tolist()) if pair else (df.text.astype(str).tolist(),)
    return tok(*texts, truncation=True, max_length=longest)["input_ids"], [lab.index(v) if lab else v for v in df.labels], pair, C


if "--frozen" not in sys.argv:
    for task in ("sts", "old"):
        ids, y, pair, C = rows(task, 160)
        for head in ("A0", "V3zero", "V3zerob", "V3clsz"):
            torch.manual_seed(0)
            if head == "A0":
                m = DualPoolingClassifier.from_pretrained(P, num_labels=C, tokenizer=tok, **VARIANTS["A0"]); W = m.head.classifier
            else:
                m = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **EM_VARIANTS[head]); m.fit_start(ids[:128], y[:128], tok.pad_token_id, fp16=False); W = m.head.out
            e = tok.pad({"input_ids": ids[128:144]}, return_tensors="pt"); yb = torch.tensor(y[128:144], dtype=torch.float if C == 1 else torch.long)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-5, eps=1e-8, weight_decay=1e-8); m.train(); before = {n: p.detach().clone() for n, p in m.named_parameters()}
            out = m(e["input_ids"], e["attention_mask"], labels=yb); out.loss.backward()
            const = torch.zeros(C) if head in ("A0", "V3zero") else torch.tensor(y[:128]).float().mean()[None] if C == 1 else torch.tensor([y[:128].count(k) / 128 for k in range(C)])
            got = out.logits.float().softmax(-1) if head in ("V3zerob", "V3clsz") and C > 1 else out.logits; zero = torch.allclose(got.float(), const.float().expand_as(got), atol=1e-6)      # the constant: mean target, class shares
            enc = max(p.grad.abs().max().item() for p in m.encoder.parameters() if p.grad is not None); own = W.weight.grad.abs().max().item(); opt.step()
            step = W.weight.detach().abs(); still = max((p - before[n]).abs().max().item() for n, p in m.named_parameters() if n.startswith("encoder.") or "query" in n)
            opt.zero_grad(); m(e["input_ids"], e["attention_mask"], labels=yb).loss.backward(); enc2 = max(p.grad.abs().max().item() for p in m.encoder.parameters() if p.grad is not None)
            m.eval(); z = m(e["input_ids"], e["attention_mask"]).logits
            with tempfile.TemporaryDirectory() as d:
                m.save_pretrained(d); same = torch.equal(type(m).from_pretrained(d).eval()(e["input_ids"], e["attention_mask"]).logits, z)
            print(f"{task} {head}: logits as they should be {zero} ({got[0].tolist()}), gradient of the encoder {enc:.1e}, of the classifier {own:.1e}; first step: classifier moved by {step.min():.2e} to {step.max():.2e} (rate 2e-5), encoder and queries by {still:.1e}; second step: gradient of the encoder {enc2:.1e}; reloaded the same {same}")
            assert zero and enc == 0 and own > 0 and still < 1e-9 and enc2 > 0 and same and step.max() < 2.01e-5
else:
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from scipy.stats import spearmanr
    rates = [float(x) for x in sys.argv[sys.argv.index("--rates") + 1].split(",")] if "--rates" in sys.argv else None; task = sys.argv[sys.argv.index("--frozen") + 1]; ids, y, pair, C = rows(task, longest=512); tr, dv = train_test_split(list(range(len(y))), test_size=0.2, random_state=0)
    score = lambda z, t: 100 * (spearmanr(z[:, 0], t)[0] if C == 1 else f1_score(t, z.argmax(1), average="macro"))
    for head in ("V3cls", "V3rand")[rates is not None:]:                                        # [CLS] alone; all views (random queries, as in V3zero and V3cold)
        torch.manual_seed(777); m = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **EM_VARIANTS[head]).cuda().eval()
        m.fit_start([ids[i] for i in tr], [y[i] for i in tr], tok.pad_token_id); F = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for part in (tr, dv):
                order = sorted(range(len(part)), key=lambda k: len(ids[part[k]])); X = [None] * len(part)
                for s in range(0, len(order), 16):
                    b = order[s:s + 16]; e = tok.pad({"input_ids": [ids[part[k]] for k in b]}, return_tensors="pt").to("cuda"); hid = m.encode(e["input_ids"], e["attention_mask"])
                    with torch.autocast("cuda", enabled=False): f = m.head.features(*hid)       # fp32, as in forward()
                    for k, v in zip(b, f): X[k] = v.float()
                F.append((torch.stack(X) - m.head.mu) / m.head.sd)
        Xt, Xd = F; D = Xt.shape[1]; yt = torch.tensor([y[i] for i in tr], device="cuda", dtype=torch.float if C == 1 else torch.long); yd = [y[i] for i in dv]
        solved = (Xd @ m.head.out.weight.T + m.head.out.bias).detach().cpu(); T = 5 * (len(tr) // 32); res = {}
        for start, rate in [(x, r) for r in rates or [1.0] for x in ("random", "zero")]:
            torch.manual_seed(777); W = torch.nn.Linear(D, C).cuda()
            if start == "zero": torch.nn.init.zeros_(W.weight); torch.nn.init.zeros_(W.bias)
            w0 = W.weight.detach().clone(); opt = torch.optim.AdamW(W.parameters(), lr=2e-5 * rate, eps=1e-8, weight_decay=1e-8); sch = get_linear_schedule_with_warmup(opt, int(.06 * T), T); g = torch.Generator().manual_seed(777); step = 0; curve = []
            while step < T:
                for b in torch.randperm(len(tr), generator=g).split(32):
                    if len(b) < 32 or step == T: continue
                    z = W(torch.nn.functional.dropout(Xt[b.cuda()], .1)); loss = torch.nn.functional.mse_loss(z[:, 0], yt[b.cuda()]) if C == 1 else torch.nn.functional.cross_entropy(z, yt[b.cuda()])
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1
                    if step in (T // 10, T // 2, T): curve.append(round(float(score(W(Xd).detach().cpu(), yd)), 1))
            if rates:
                d = (W.weight.detach() - w0).abs(); print(f"{task} all views (D = {D}), encoder frozen, head rate x{rate:g}, from {start:6s}: dev {curve} after a tenth, half, all steps; a weight moved {d.mean():.4f} on average, {d.max():.4f} at most (sum of the steps {2e-5 * rate * T / 2:.4f}, 1/sqrt(D) {D ** -.5:.4f})", flush=True)
            res[start] = (curve, W.weight.detach().square().mean().sqrt().item(), torch.nn.functional.cosine_similarity(W.weight.flatten(), w0.flatten(), 0).item() if start == "random" else torch.nn.functional.cosine_similarity(W.weight.flatten(), m.head.out.weight.flatten(), 0).item())
        print(f"{task} {'[CLS] alone' if head == 'V3cls' else 'all views'} (D = {D}, {T} steps, encoder frozen), dev x100: solved {score(solved, yd):.1f} (rms of a weight {m.head.out.weight.square().mean().sqrt():.4f}) | from zero {res['zero'][0]} after a tenth, half, all steps (rms {res['zero'][1]:.4f}, cosine with the solution {res['zero'][2]:.2f})"
              f" | from random {res['random'][0]} (rms {res['random'][1]:.4f}, cosine with its start {res['random'][2]:.3f})", flush=True)
