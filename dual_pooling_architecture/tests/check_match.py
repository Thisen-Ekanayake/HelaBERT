"""P4: detecting k matched token pairs among m x n. Unit-variance tokens in R^H, matched pairs with correlation r.
pool-then-compare  S1 = <mean x, mean y> * mn / sqrt(H mn)          mean shift k r sqrt(H / (mn))
compare-then-pool  S2 = mean_i max_j <x_i, y_j> / sqrt(H)            mean shift about (k / m)(r sqrt(H) - e_n), e_n = E max of n normals"""
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(0)
def emax(n, R=20000): return rng.normal(size=(R, n)).max(1)
print(f"{'m':>3} {'n':>4} {'k':>2} {'r':>4} | d' pool-first (theory) | d' compare-first (theory) | ratio | accuracy pool-first, compare-first")
H, R = 64, 3000
for m, n, k, r in ((7, 187, 1, .7), (7, 187, 2, .7), (7, 187, 2, .5), (9, 7, 2, .7), (16, 134, 2, .7), (7, 20, 2, .7)):
    s = np.zeros((2, 2, R))
    for y in (0, 1):
        x = rng.normal(size=(R, m, H)); z = rng.normal(size=(R, n, H))
        if y: z[:, :k] = r * x[:, :k] + (1 - r * r) ** .5 * z[:, :k]          # which rows match is irrelevant to both statistics
        g = np.einsum("rih,rjh->rij", x, z, optimize=True) / H ** .5
        s[0, y], s[1, y] = g.sum((1, 2)) / (m * n) ** .5, g.max(2).mean(1)
    d = (s[:, 1].mean(1) - s[:, 0].mean(1)) / s[:, 0].std(1)                 # in units of the null standard deviation, as in the formulas
    e = emax(n); t1 = k * r * (H / (m * n)) ** .5
    # shift of one matched token: E max(max of n-1 noise, N(r sqrt H, 1 + r^2)) - E max of n
    a = emax(n - 1); hit = np.maximum(a, r * H ** .5 + (1 + r * r) ** .5 * rng.normal(size=a.shape)); t2 = (k / m) * (hit.mean() - e.mean()) / (e.std() / m ** .5)
    acc = [np.mean(np.concatenate([q[1] > c, q[0] <= c])) for q in s for c in [(q[1].mean() + q[0].mean()) / 2]]
    print(f"{m:3d} {n:4d} {k:2d} {r:4.1f} | {d[0]:8.2f} ({t1:5.2f})       | {d[1]:8.2f} ({t2:5.2f})          | {d[1] / d[0]:5.1f} | {acc[0]:.3f}, {acc[1]:.3f}")
