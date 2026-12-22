"""When is a point between the start and the fine-tuned model better than both? In the linearised network
f((1-a) theta0 + a theta1) = (1-a) f0 + a f1, so for squared loss with error risks R0, R1 and cross term C = E e0 e1
    R(a) = (1-a)^2 R0 + a^2 R1 + 2 a (1-a) C,   a* = (R0 - C) / (R0 + R1 - 2C),   R(a*) = (R0 R1 - C^2) / (R0 + R1 - 2C).
a* is strictly between 0 and 1 exactly when C < min(R0, R1); equal risks give a* = 1/2 and the gain (1 - rho)/2 of the risk. The
midpoint beats the fine-tuned end iff R0 + 2C < 3 R1. A random start has R0 >> R1 and loses.
Part 1 checks the formulas by simulation; part 2 the linearisation, on a small network with the start's distance as a knob."""
import numpy as np
import torch

rng = np.random.default_rng(0)
worst = 0
for R0, R1, rho in ((1, 1, .8), (1.2, 1, .8), (1.5, 1, .6), (4, 1, .3)):
    C = rho * (R0 * R1) ** .5
    e0, e1 = rng.multivariate_normal([0, 0], [[R0, C], [C, R1]], 400000).T
    grid = np.linspace(-.5, 1.5, 401)
    emp = [np.mean(((1 - a) * e0 + a * e1) ** 2) for a in grid]
    star, best = (R0 - C) / (R0 + R1 - 2 * C), (R0 * R1 - C * C) / (R0 + R1 - 2 * C)
    half = (R0 + R1 + 2 * C) / 4
    worst = max(worst, abs(min(emp) - best), abs(grid[int(np.argmin(emp))] - star))
    print(f"R0 {R0} R1 {R1} rho {rho}: a* {star:.2f} (simulated {grid[int(np.argmin(emp))]:.2f}), R(a*) {best:.3f} ({min(emp):.3f}), "
          f"midpoint {half:.3f} {'better' if R0 + 2 * C < 3 * R1 else 'worse'} than the fine-tuned end")
print(f"largest deviation {worst:.3f}")

torch.manual_seed(0)
d, w, X = 20, 512, torch.randn(4000, 20)
net = lambda W, V, x: torch.tanh(x @ W) @ V / w ** .5                                     # noqa: E731
W0, V0 = torch.randn(d, w), torch.randn(w, 1)
for eps in (.01, .1, .3, 1., 3.):                                                          # size of the change per weight
    dW, dV = eps * torch.randn(d, w) / w ** .5 * 3, eps * torch.randn(w, 1) / w ** .5 * 3
    f0, f1, fm = net(W0, V0, X), net(W0 + dW, V0 + dV, X), net(W0 + dW / 2, V0 + dV / 2, X)
    print(f"weights change by {eps * 3 / w ** .5:.4f} each: |f(midpoint) - mean of the ends| / |f1 - f0| = "
          f"{((fm - (f0 + f1) / 2).norm() / (f1 - f0).norm()).item():.3f}")
