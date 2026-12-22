"""Queries fitted without the row's own label (honest=True). (1) The downdate of ridge_loo against refits without row i; (2) the attention
features of a row against those of a query refitted without it; (3) labels that have nothing to do with the texts: the leave-one-out loss has to be
the loss on new texts, not lower; (4) real evidence in one token: what honest queries cost or gain."""
import os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch; torch.set_num_threads(8)
import torch.nn.functional as F
from dual_pooling_em import EMDualPoolingHead, ridge_loo
g = torch.Generator().manual_seed(0)
for n, D, C in ((60, 25, 3), (60, 200, 3), (60, 200, 1)):
    X = torch.randn(n, D, generator=g).double() * 2 + 1; y = torch.randint(0, C, (n,), generator=g) if C > 1 else torch.randn(n, generator=g).double()
    W, b, info, (E, G) = ridge_loo(X, y, C, downdate=True); T = (F.one_hot(y, C) if C > 1 else y[:, None]).double(); sd = X.std(0); err = 0
    for i in range(0, n, 7):                                                # refit without row i, features scaled as in the full fit
        k = torch.arange(n) != i; Z = X[k] / sd; c = Z.mean(0)
        w = torch.linalg.solve((Z - c).T @ (Z - c) + info["lam"] * torch.eye(D).double(), (Z - c).T @ (T[k] - T[k].mean(0))).T * info["slope"] / sd
        err = max(err, ((W.double() - torch.outer(E[i], G[i]).double() - w).abs().max() / w.abs().max()).item())
    print(f"n {n} D {D} C {C}: weights without row i, downdate against refit, largest relative error {err:.1e}")


def fit(X, m, y, C, **kw):
    head = EMDualPoolingHead(X.shape[-1], C, False, dropout=0.0, **kw).eval(); zero = torch.zeros_like(m)
    batches = lambda: ((X[s:s + 256], m[s:s + 256], zero[s:s + 256], torch.arange(s, min(s + 256, len(X)))) for s in range(0, len(X), 256))
    head.fit_start(batches, y); return head


H, L = 128, 24
def texts(n, signal):
    X = torch.randn(n, L + 1, H, generator=g); y = torch.randint(0, 2, (n,), generator=g); m = torch.ones(n, L + 1, dtype=torch.bool); m[:, 0] = False
    if signal: X[torch.arange(n), torch.randint(1, L + 1, (n,), generator=g)] += signal * (2 * y - 1)[:, None] * F.normalize(torch.ones(H), dim=0)
    return X, m, y
for signal, n in ((0.0, 300), (0.0, 1500), (4.0, 300), (4.0, 1500)):
    r = {h: [] for h in (False, True)}
    for rep in range(5):
        X, m, y = texts(n, signal); Xt, mt, yt = texts(3000, signal)
        for h in r:
            head = fit(X, m, y, 2, rounds=2, one_se=True, honest=h); z = head(Xt, mt, torch.zeros_like(mt))
            r[h].append((head.info["loo_loss"], F.cross_entropy(z, yt).item(), (z.argmax(1) == yt).float().mean().item(), head.info["leverage"]))
    for h, v in r.items():
        a = torch.tensor(v).mean(0); print(f"signal {signal} n {n:4d} {'honest' if h else 'as now':7s}: leave-one-out loss {a[0]:.3f}, loss on new texts {a[1]:.3f}, accuracy on new texts {a[2]:.3f}, leverage {a[3]:.2f}")
# (2) what fit_start does for row i, against doing the whole E-step again without row i's label: the attention features of row i
for C in (3, 1):
    X, m, _ = texts(200, 0.0); y = torch.randint(0, 3, (200,), generator=g) if C > 1 else torch.randn(200, generator=g); K = max(C, 2)
    T = (F.one_hot(y, C) if C > 1 else y[:, None]).double(); means = X[:, 1:].mean(1); Z = torch.cat([X[:, 0], means], 1); v = (X[:, 1:] - means[:, None]).flatten(0, 1)
    cov = (v.T @ v, len(v)); W, _, info, (E, G) = ridge_loo(Z, y, C, downdate=True); two = lambda M, d: torch.cat([M, -M], d) if C == 1 else M - M.mean(d, keepdim=True)
    q, own = EMDualPoolingHead.unit(two(W, 0)[:, H:], cov, two(E, 1), G[:, H:][:, None]); head = EMDualPoolingHead(H, C, False, dropout=0.0); head.query["0"].data = q; err, change = 0, 0
    for i in range(0, 200, 23):
        k = torch.arange(200) != i; Q = Z[k].double() / Z.double().std(0); c = Q.mean(0)
        w = torch.linalg.solve((Q - c).T @ (Q - c) + info["lam"] * torch.eye(2 * H).double(), (Q - c).T @ (T[k] - T[k].mean(0))).T / Z.double().std(0)
        q_i, _ = EMDualPoolingHead.unit(two(w, 0)[:, H:].float(), cov); x, mi = X[i:i + 1], m[i:i + 1]; no = torch.zeros_like(mi)
        a = head.features(x, mi, no, own={"0": tuple(o[i:i + 1] for o in own)}); plain = head.features(x, mi, no); head.query["0"].data = q_i; b = head.features(x, mi, no); head.query["0"].data = q
        err, change = max(err, (a - b).abs().max().item()), max(change, (plain - b).abs().max().item())
    print(f"C {C}: attention features of a row, downdate against a query refitted without it: largest difference {err:.1e} (ordinary query: {change:.2f})")
# (5) frozen: after the fit no parameter of the head is trained
head = fit(*texts(300, 3.0), 2, rounds=2, one_se=True, honest=True, freeze=True); print("frozen:", not any(p.requires_grad for p in head.parameters()))
