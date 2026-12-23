"""V3att (means=False): the classifier reads [c ; every a_k], the mean views only give the first queries. (1) Its features are those of V3 without the
mean columns; (2) the second EM round done by hand, from the weights of the first fit, gives the head that fit_start gives, with and without the mean
views; (3) how much of the mean view do the attention views contain? On real texts: (a_1 + ... + a_K) / K against m, relative to how much m varies."""
import os, sys, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch; torch.set_num_threads(4)
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier, EMDualPoolingHead, mean_pool, ridge_loo, standardise
g = torch.Generator().manual_seed(1); H, L, n = 32, 12, 400


def rows(pair):
    X = torch.randn(n, 2 * L + 1, H, generator=g); ma = torch.zeros(n, 2 * L + 1, dtype=torch.bool); mb = ma.clone(); ma[:, 1:L + 1] = True; mb[:, L + 1:] = pair
    y = torch.randint(0, 3, (n,), generator=g); X[torch.arange(n), torch.randint(1, L + 1, (n,), generator=g)] += 3 * torch.eye(3, H)[y]
    return (X, X + torch.randn(X.shape, generator=g)), ma, mb, y                          # two "layers"


for pair in (False, True):
    X, ma, mb, y = rows(pair); go = lambda: ((tuple(x[s:s + 128] for x in X), ma[s:s + 128], mb[s:s + 128], torch.arange(s, min(s + 128, n))) for s in range(0, n, 128))
    kw = dict(dropout=0.0, one_se=True, tok=("emb", "last")); made = {}
    for means in (True, False):
        one, two = (EMDualPoolingHead(H, 3, pair, means=means, rounds=r, **kw).eval() for r in (1, 2)); one.fit_start(go, y); two.fit_start(go, y); made[means] = one
        K, off, W = one.K, H + sum(one.dims) if means else H, one.out.weight / one.sd.float()       # raw weights of the first fit
        cov = {j: [(x - mean_pool(x, m)[:, None])[m] for x, m in [one.streams(X, ma, mb)[1][int(j)]]][0] for j in one.query}
        for j in one.query:                                                                 # q_k: what view k says for class k, against the other classes
            d = one.dims[int(j)]; B = W[:, off:off + K * d].reshape(K, K, d); off += K * d
            q = torch.stack([B[k, k] - sum(B[c, k] for c in range(K) if c != k) / (K - 1) for k in range(K)]); one.query[j].data = q / (cov[j] @ q.T).pow(2).mean(0).sqrt()[:, None]
        assert off == W.shape[1]
        f = one.features(X, ma, mb); mu, sd = standardise(f); w, b, info = ridge_loo((f - mu.float()) / sd.float(), y, 3, one_se=True)
        # fit_start keeps the round with the lower loss; both losses are compared here, and the queries where round 2 was kept
        dq = max((one.query[j] - two.query[j]).abs().max().item() for j in one.query) if two.info["round"] == 2 else float("nan")
        print(f"{'pair' if pair else 'text'} means={means}: D {len(two.mu)}, round kept {two.info['round']}, loss of round 2 by hand {info['loo_loss']:.6f}, in fit_start {two.info['loo_round2_sharp1.0']:.6f}, queries differ by {dq:.1e}")
        assert abs(info["loo_loss"] - two.info["loo_round2_sharp1.0"]) < 1e-5
    full, att = made[True], EMDualPoolingHead(H, 3, pair, means=False, **kw)
    for j in full.query: att.query[j].data = full.query[j].data
    a, b = full.features(X, ma, mb), att.features(X, ma, mb); print("  features = those of V3 without the mean columns:", torch.equal(b, torch.cat([a[:, :H], a[:, full.n_mean:]], 1)))

if "--real" in sys.argv:
    from transformers import AutoTokenizer, logging; logging.set_verbosity_error()
    import run_sinhala_glue as G
    P = os.path.join(ROOT, "eval/models/helabert_small_new"); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
    for task in ("old", "sts", "sa"):
        df = getattr(G, f"data_{task}")()[0].iloc[:600]; pair = "text_a" in df; lab, C = G.TASK_CFG[task][1], G.TASK_CFG[task][2]
        texts = (df.text_a.astype(str).tolist(), df.text_b.astype(str).tolist()) if pair else (df.text.astype(str).tolist(),)
        ids = tok(*texts, truncation=True, max_length=128)["input_ids"]; y = [lab.index(v) if lab else v for v in df.labels]
        m = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **EM_VARIANTS["V3"]).eval(); m.fit_start(ids[:400], y[:400], tok.pad_token_id, fp16=False)
        out = []
        with torch.no_grad():
            for s in range(400, 600, 50):
                e = tok.pad({"input_ids": ids[s:s + 50]}, return_tensors="pt"); hid = m.encode(e["input_ids"], e["attention_mask"]); out.append(m.head.features(*hid))
        f, h, off, off_m, res = torch.cat(out), m.head, m.head.n_mean, m.head.n_cls, []
        for j, d in enumerate(h.dims):                                                      # stream by stream
            A, M = f[:, off:off + h.K * d].reshape(-1, h.K, d), f[:, off_m:off_m + d]; off += h.K * d; off_m += d; v = (M - M.mean(0)).pow(2).sum()
            res.append(f"{1 - (A.mean(1) - M).pow(2).sum() / v:.2f} (one view {1 - (A[:, 0] - M).pow(2).sum() / v:.2f})")
        print(f"{task}: share of the mean view's variance that the average of the attention views gives, per stream: " + ", ".join(res))
