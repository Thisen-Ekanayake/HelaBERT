"""Queries fitted without the row's own label (honest=True). (1) The downdate of ridge_loo against refits without row i; (2) the token
scores against a query rebuilt from such a refit; (3) labels that have nothing to do with the texts: the leave-one-out loss has to be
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
# (5) loo_train: in training mode a train row gets the logits of the leave-one-out scores (dropout 0), so their loss is the loo loss
for C, kw in ((2, {}), (2, dict(em_tok=False)), (1, {})):
    X, m, y = texts(400, 3.0); y = y if C > 1 else y.float() + .1 * torch.randn(400, generator=g)
    head = fit(X, m, y, C, rounds=2, one_se=True, honest=True, loo_train=True, freeze=True, **kw).train(); loss = lambda z: (F.cross_entropy(z, y) if C > 1 else F.mse_loss(z[:, 0], y)).item()
    head.rows = torch.arange(400); a = loss(head(X, m, torch.zeros_like(m))); head.eval(); b = loss(head(X, m, torch.zeros_like(m)))
    print(f"C {C} {kw}: loss of the train rows without their own label {a:.4f}, leave-one-out loss {head.info['loo_loss']:.4f}, usual train loss {b:.4f}; frozen {not any(p.requires_grad for p in head.parameters())}")
