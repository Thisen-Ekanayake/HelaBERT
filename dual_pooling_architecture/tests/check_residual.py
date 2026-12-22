"""At the closed-form start the residual on the train rows is (nearly) uncorrelated with every feature: Z'(S - T) = -lam W, so
what is left for the encoder is information the features do not hold yet. A random start leaves the whole label correlated."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "dual_pooling_architecture")]
import torch
from dual_pooling_em import ridge_loo, standardise
torch.manual_seed(0); n, D, C = 4000, 600, 3
y = torch.randint(0, C, (n,)); X = torch.randn(n, D).double() + 0.12 * torch.randn(C, D).double()[y]
T = torch.nn.functional.one_hot(y, C).double(); mu, sd = standardise(X); Z = (X - mu) / sd
W, b, info = ridge_loo(X, y, C)
S = (X @ W.double().T + b) ; S0 = S / info["slope"]; S0 = S0 - S0.mean(0) + T.mean(0)               # undo the calibration: the ridge scores
lhs = Z.T @ (S0 - T); rhs = -info["lam"] * (W.double().T * sd[:, None]) / info["slope"]
print(f"normal equations Z'(S - T) = -lam W: relative error {(lhs - rhs).norm() / rhs.norm():.1e}")
def corr(R):                                                                                        # largest and rms correlation of a feature with a residual
    R = (R - R.mean(0)) / R.std(0); c = Z.T @ R / n; return c.abs().max().item(), c.square().mean().sqrt().item()
W0 = torch.nn.Linear(D, C).weight.detach().double() ; P0 = torch.softmax(Z @ W0.T, 1); P = torch.softmax(S, 1)
print("correlation of features with y - p, max / rms:  random start %.3f / %.3f   closed form %.3f / %.3f   (noise level 1/sqrt n = %.3f)" % (*corr(T - P0), *corr(T - P), n ** -0.5))
print("log loss: random start %.3f, closed form %.3f" % tuple(-torch.log(p[torch.arange(n), y]).mean() for p in (P0, P)))
