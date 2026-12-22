"""mixing_weight against brute force, and the regimes it must get right: equal and useless starts, one-output regression."""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "dual_pooling_architecture")]
import numpy as np, torch
from scipy.optimize import minimize
from scipy.special import log_softmax
from dual_pooling_em import interpolate, mixing_weight
rng = np.random.default_rng(0)


def brute(y, z0, z1):
    f0, f1 = (z - z.mean(1, keepdims=True) for z in (z0, z1)); n, C = f0.shape
    f0, f1, s0, s1 = f0 / f0.std(), f1 / f1.std(), f0.std(), f1.std()
    loss = lambda p: -log_softmax(p[0] * f0 + p[1] * f1 + p[2:], -1)[np.arange(n), y].mean()
    r = min((minimize(loss, np.r_[a, b, np.zeros(C)], method="L-BFGS-B", bounds=[(0, None)] * 2 + [(None, None)] * C, options=dict(maxiter=500, ftol=1e-14, gtol=1e-9))
             for a, b in ((.5, .5), (1, 0.1), (.1, 1))), key=lambda r: r.fun)
    w = r.x[:2] / (s0, s1); return w[1] / w.sum()


worst = 0
for name, C, e0, e1, scale in (("equal, independent errors", 3, 1, 1, 1), ("start twice as noisy", 3, 2, 1, 1), ("useless start", 2, 50, 1, 1),
                               ("useless tuned model", 2, 1, 50, 1), ("overconfident tuned model", 2, 1, 1, 10), ("start against the label", 2, -1, 1, 1)):
    y = rng.integers(0, C, 1500); T = np.eye(C)[y] * 2
    z0 = (T + abs(e0) * rng.normal(size=T.shape)) * np.sign(e0); z1 = scale * (T + e1 * rng.normal(size=T.shape))
    t0 = time.time(); a = mixing_weight(y, z0, z1); ms = 1000 * (time.time() - t0); b = brute(y, z0, z1); worst = max(worst, abs(a - b))
    print(f"{name:27s} a = {a:.3f} (brute force {b:.3f}), {ms:.0f} ms")
y = rng.normal(size=800)
for name, e0, e1 in (("regression, equal errors", 1, 1), ("regression, bad start", 6, 1), ("regression, start reversed", -1, 1)):
    z0, z1 = np.sign(e0) * (y + abs(e0) * rng.normal(size=800)), y + e1 * rng.normal(size=800)
    print(f"{name:27s} a = {mixing_weight(y, z0, z1):.3f}")
print(f"largest difference to brute force {worst:.4f}")
m0, m1 = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2); x = torch.randn(5, 3); m = torch.nn.Linear(3, 2)
m.load_state_dict(interpolate(m0.state_dict(), m1.state_dict(), 0.3)); print("interpolated linear layer = mixed outputs:", torch.allclose(m(x), .7 * m0(x) + .3 * m1(x), atol=1e-6))
