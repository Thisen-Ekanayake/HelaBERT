"""When do more features cost something, and does the leave-one-out loss of ridge_loo see it? (dual_pooling_v3.md, section 4)
n train rows, D1 features with a weak signal (a common factor plus independent noise), and D2 more features that are either pure
noise or carry a second, independent signal. Test accuracy, leave-one-out loss, chosen penalty; 10 draws each."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch; torch.set_num_threads(8)
from dual_pooling_em import ridge_loo
n, m, D1 = 1500, 4000, 400


def draw(D2, useful, g):
    N = n + m; y = torch.randint(0, 2, (N,), generator=g); s = (2 * y - 1).float()
    def block(D, amp):
        d = torch.randn(D, generator=g); d = d / d.norm()
        common = torch.randn(N, 20, generator=g) @ torch.randn(20, D, generator=g) / 4           # correlated features, as encoders have
        return amp * s[:, None] * d + torch.randn(N, D, generator=g) + common
    X = torch.cat([block(D1, 1.2)] + ([block(D2, 1.0 if useful else 0.0)] if D2 else []), 1)
    return X, y


res = {}
for useful in (False, True):
    for D2 in (0, 800, 3200):
        r = []
        for seed in range(10):
            X, y = draw(D2, useful, torch.Generator().manual_seed(seed))
            W, b, info = ridge_loo(X[:n], y[:n], 2)
            r.append((((X[n:] @ W.T + b).argmax(1) == y[n:]).float().mean().item(), info["loo_loss"], info["lam"] / X.shape[1]))
        res[useful, D2] = r
        a, l, lam = (sum(v) / len(r) for v in zip(*r)); base = res[useful, 0]
        agree = sum((x[0] > z[0]) == (x[1] < z[1]) for x, z in zip(r, base))
        print(f"{'useful' if useful else 'noise ':7s} D2 {D2:5d}: test acc {a:.3f}  loo loss {l:.4f}  penalty per feature {lam:.2g}"
              + (f"  | loo picks the better of (D1, D1 + D2) {agree}/10" if D2 else ""))
# one vote per feature: with a strong penalty W is Z'(T - t0) / lam
X, y = draw(3200, False, torch.Generator().manual_seed(0)); X = X[:n].double(); Z = (X - X.mean(0)) / X.std(0); T = torch.nn.functional.one_hot(y[:n], 2).double()
for k in (1, 10, 100):
    lam = k * Z.shape[1]; W = Z.T @ torch.linalg.solve(Z @ Z.T + lam * torch.eye(n).double(), T - T.mean(0)); V = Z.T @ (T - T.mean(0)) / lam
    print(f"penalty {k:3d} per feature: cosine of W with the sum of votes {torch.cosine_similarity(W.flatten(), V.flatten(), dim=0):.3f}")
