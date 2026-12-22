import os
import sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import lab_heads as L
torch.manual_seed(0); CE = torch.nn.functional.cross_entropy
def brute(X, T, lam):
    mu, sd = L._standardise(X); Z = (X - mu) / sd; n = len(X); out = []
    Z1 = torch.cat([Z, torch.ones(n, 1).double()], 1); P = lam * torch.eye(Z1.shape[1]).double(); P[-1, -1] = 0
    for i in range(n):
        k = torch.arange(n) != i
        out.append(Z1[i] @ torch.linalg.solve(Z1[k].T @ Z1[k] + P, Z1[k].T @ T[k]))
    return torch.stack(out)
for n, D in ((60, 8), (30, 50)):
    X = torch.randn(n, D).double(); y = torch.randint(0, 3, (n,)); T = torch.nn.functional.one_hot(y, 3).double()
    lam = 0.5 * D; mu, sd = L._standardise(X); Z = (X - mu) / sd; t0 = T.mean(0)
    e, V = torch.linalg.eigh(Z.T @ Z); k = e > e.max() * 1e-10; e, V = e[k], V[:, k]; U = Z @ V / e.sqrt(); f = e / (e + lam)
    S = U @ (f[:, None] * (U.T @ (T - t0))) + t0; h = ((U ** 2) @ f + 1 / n)[:, None]
    print(f"n={n} D={D}: leave-one-out vs refit, max diff {(((S - h * T) / (1 - h)) - brute(X, T, lam)).abs().max():.1e}")
def case(name, n, D, C, k, noise=0.0):
    w = torch.zeros(C, D).double(); w[:, :k] = torch.randn(C, k).double(); X, Q = torch.randn(n, D).double(), torch.randn(5000, D).double()
    lab = lambda A: (A @ w.T + noise * torch.randn(len(A), C)).argmax(1)
    y, q = lab(X), lab(Q); W, b, info = L.ridge_loo(X.float(), y, C); z = Q.float() @ W.T + b
    print(f"{name}: test acc {(z.argmax(1) == q).float().mean():.3f} log loss {CE(z, q):.3f}, leave-one-out {info['loo_loss']:.3f}, slope {info['slope']:.3g}, lam/D {info['lam'] / D:.3g}")
case("n=400 D=20 C=3", 400, 20, 3, 20); case("n=300 D=900 C=2", 300, 900, 2, 5); case("n=3000 D=5000 C=3 noisy", 3000, 5000, 3, 50, 3.0)
X = torch.randn(400, 20); y = torch.randint(0, 3, (400,)); W, b, i = L.ridge_loo(X, y, 3); print("noise labels: loo %.3f (chance 1.099) |W| %.4f" % (i["loo_loss"], W.norm()))
w = torch.randn(20); yr = (X @ w) * 0.3 + 0.5; W, b, i = L.ridge_loo(X, yr, 1); print("regression: max error %.4f" % ((X @ W.T + b).squeeze() - yr).abs().max())
