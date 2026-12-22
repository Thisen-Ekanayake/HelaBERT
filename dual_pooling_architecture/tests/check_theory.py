"""Monte Carlo checks of the propositions behind the segment-aware dual pooling head."""
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
rng = np.random.default_rng(0)

print("P1 dilution: Bayes accuracy from p_a and from the joint mean p = pi p_a + (1-pi) p_b (b uninformative)")
H, N, D2 = 16, 200000, 4.0                                     # Mahalanobis^2 of segment a
A = rng.normal(size=(H, H)); S = A @ A.T / H + 0.1 * np.eye(H); L = np.linalg.cholesky(S)
d = L @ (lambda v: v / np.linalg.norm(v))(rng.normal(size=H)) * D2 ** 0.5
for pi, tau in ((0.100, 1.0), (0.100, 0.1 / 0.9), (0.036, 1.0), (0.467, 1.0)):
    y = rng.integers(0, 2, N); pa = rng.normal(size=(N, H)) @ L.T + np.outer(y, d); pb = tau ** .5 * rng.normal(size=(N, H)) @ L.T
    acc = lambda p, m: np.mean(((p - m / 2) @ np.linalg.solve(S, d) > 0) == y)      # LDA direction is the same for both
    f = pi ** 2 / (pi ** 2 + tau * (1 - pi) ** 2)
    print(f"  pi={pi:.3f} tau={tau:.2f}: p_a {acc(pa, d):.4f} (theory {norm.cdf(D2 ** .5 / 2):.4f}) | joint {acc(pi * pa + (1 - pi) * pb, pi * d):.4f}"
          f" (theory {norm.cdf((D2 * f) ** .5 / 2):.4f}), factor on Delta^2 {f:.4f}")

print("P2 relation: matched pairs have correlation rho per coordinate, mismatched pairs are independent, same marginals")
H, rho, N = 32, 0.35, 100000
y = rng.integers(0, 2, N); a = rng.normal(size=(N, H)); b = np.where(y[:, None] == 1, rho * a + (1 - rho ** 2) ** .5 * rng.normal(size=(N, H)), rng.normal(size=(N, H)))
llr = (-0.5 * np.log(1 - rho ** 2) - (a ** 2 - 2 * rho * a * b + b ** 2) / (2 * (1 - rho ** 2)) + (a ** 2 + b ** 2) / 2).sum(1)
form = (-0.5 * np.log(1 - rho ** 2) + (-rho ** 2 * (a - b) ** 2 + 2 * rho * (1 - rho) * a * b) / (2 * (1 - rho ** 2))).sum(1)
print(f"  LLR = linear in ((a-b)^2, a*b): max |difference| {np.abs(llr - form).max():.1e}; Bayes accuracy {np.mean((llr > 0) == y):.4f}")
def lda(F):
    n = N // 2; Z, t = F[:n], y[:n]; m1, m0 = Z[t == 1].mean(0), Z[t == 0].mean(0); R = np.vstack([Z[t == 1] - m1, Z[t == 0] - m0])
    w = np.linalg.solve(R.T @ R / n + 1e-6 * np.eye(F.shape[1]), m1 - m0); return np.mean(((F[n:] - (m1 + m0) / 2) @ w > 0) == y[n:])
for name, F in (("[a, b]", np.hstack([a, b])), ("[|a-b|, a*b]", np.hstack([np.abs(a - b), a * b])), ("[(a-b)^2, a*b]", np.hstack([(a - b) ** 2, a * b]))):
    print(f"  best linear rule on {name:15s} {lda(F):.4f}")

print("P3 evidence regimes: n tokens N(0, I); under y = 1 a share eps of them is shifted by delta. Accuracy (threshold on held-out half)")
def best_acc(s, y):
    n = len(y) // 2; o = np.argsort(s[:n]); t = y[:n][o]; c = np.cumsum(1 - t) + t.sum() - np.cumsum(t); th = s[:n][o][c.argmax()]
    return np.mean((s[n:] > th) == y[n:])
for n, k, dl in ((128, 128, 0.2), (128, 16, 1.0), (128, 1, 4.5), (16, 1, 3.5)):
    N = 40000; y = rng.integers(0, 2, N); x = rng.normal(size=(N, n)); x[:, :k] += dl * y[:, None]; eps = k / n    # projection on delta/|delta|
    ell = dl * x - dl ** 2 / 2
    bayes = np.logaddexp(np.log1p(-eps) if eps < 1 else -np.inf, np.log(eps) + ell).sum(1)
    mean, lme = x.mean(1), logsumexp(ell, 1) - np.log(n)
    al = np.exp(ell - logsumexp(ell, 1, keepdims=True)); att = (al * ell).sum(1); kl = (al * np.log(al * n + 1e-300)).sum(1)
    F = np.stack([mean / mean.std(), lme / lme.std()], 1); m = N // 2; from numpy.linalg import lstsq
    w = lstsq(np.c_[F[:m], np.ones(m)], y[:m], rcond=None)[0]; both = F @ w[:2]
    print(f"  n={n:3d}, {k:3d} shifted by {dl}: mean {best_acc(mean, y):.3f}  softmax-pooled {best_acc(att, y):.3f}  log-mean-exp {best_acc(lme, y):.3f}"
          f"  mean+selective {best_acc(both, y):.3f}  Bayes {best_acc(bayes, y):.3f} | LME = attention score - KL: {np.abs(lme - (att - kl)).max():.1e}")
