"""calibrated_loss against brute force, and the mixture of two models it picks in the regimes that matter (scores with known
noise): equal ends, a useless start, a useless fine-tuned model, an overconfident one, regression."""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "dual_pooling_architecture"), os.path.join(ROOT, "dual_pooling_architecture", "server")]
import numpy as np, torch
from scipy.optimize import minimize
from scipy.special import log_softmax
from mixing import calibrated_loss, interpolate
rng = np.random.default_rng(0)


def brute(y, z):
    n, C = z.shape; f = z - z.mean(1, keepdims=True); f = f / f.std()
    loss = lambda p: -log_softmax(p[0] * f + p[1:], -1)[np.arange(n), y].mean()
    return min(minimize(loss, np.r_[a, np.zeros(C)], method="L-BFGS-B", bounds=[(0, None)] + [(None, None)] * C, options=dict(maxiter=500, ftol=1e-14, gtol=1e-9)).fun for a in (.1, 1, 3))


def pick(y, z0, z1):
    return min((1.0, .75, .5, .25, .0), key=lambda w: calibrated_loss(y, (1 - w) * z0 + w * z1))


worst, ms = 0, 0
for name, C, e0, e1, scale in (("equal, independent errors", 3, 1, 1, 1), ("start twice as noisy", 3, 2, 1, 1), ("useless start", 2, 50, 1, 1),
                               ("useless tuned model", 2, 1, 50, 1), ("tuned model 10x too confident", 2, 1, 1, 10)):
    y = rng.integers(0, C, 1500); T = np.eye(C)[y] * 2
    z0 = T + e0 * rng.normal(size=T.shape); z1 = scale * (T + e1 * rng.normal(size=T.shape))
    for z in (z0, z1, z0 + z1):
        t0 = time.time(); v = calibrated_loss(y, z); ms = max(ms, 1000 * (time.time() - t0)); worst = max(worst, abs(v - brute(y, z)))
    print(f"{name:30s} weight of the fine-tuned model {pick(y, z0, z1)}   loss start {calibrated_loss(y, z0):.4f}, tuned {calibrated_loss(y, z1):.4f}, middle {calibrated_loss(y, z0 + z1):.4f}")
print(f"classes: largest difference to brute force {worst:.1e}, slowest call {ms:.0f} ms")
y = rng.normal(size=800)
for name, e0, e1 in (("regression, equal errors", 1, 1), ("regression, bad start", 6, 1)):
    z0, z1 = y + e0 * rng.normal(size=800), y + e1 * rng.normal(size=800)
    lin = np.linalg.lstsq(np.c_[z1, np.ones(800)], y, rcond=None)[1][0] / 800 / y.var()
    print(f"{name:30s} weight {pick(y, z0, z1)}   loss of the tuned model {calibrated_loss(y, z1):.6f} (least squares {lin:.6f})")
print("constant scores: %.4f (class entropy %.4f)" % (calibrated_loss([0, 1, 1, 1], np.zeros((4, 2))), -(.25 * np.log(.25) + .75 * np.log(.75))))
m0, m1, m, x = *(torch.nn.Linear(3, 2) for _ in range(3)), torch.randn(5, 3)
m.load_state_dict(interpolate(m0.state_dict(), m1.state_dict(), 0.3)); print("interpolated linear layer = mixed outputs:", torch.allclose(m(x), .7 * m0(x) + .3 * m1(x), atol=1e-6))
