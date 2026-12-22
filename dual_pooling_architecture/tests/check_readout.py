"""P5, the readout stays at its start. (1) Displacement of a linear readout under Adam with the lab's schedule on fixed
features, against the bound lr * sum of the schedule. (2) What that costs: accuracy on fixed features of a random start,
the same after training, and of the closed-form start."""
import os
import math, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch
from lab_heads import ridge_loo
torch.manual_seed(0); torch.set_num_threads(8)
def sched(t, T, w): return t / w if t < w else (T - t) / (T - w)
n, D2 = 4000, 2.0
print(f"{'D':>5} {'steps':>5} {'lr':>6} | {'bound':>7} {'max move':>8} {'rms move':>8} {'rms start':>9} {'cosine':>7} | accuracy: random start, trained, closed form, Bayes")
for D, T, lr in ((384, 500, 2e-5), (1920, 500, 2e-5), (1920, 980, 2e-5), (1920, 500, 1e-3)):
    d = torch.randn(D); d *= D2 ** .5 / d.norm()
    y = torch.randint(0, 2, (2 * n,)); X = torch.randn(2 * n, D) + (y[:, None] - .5) * d
    tr, te = slice(0, n), slice(n, None); lin = torch.nn.Linear(D, 2); W0 = lin.weight.detach().clone()
    acc = lambda W, b: ((X[te] @ W.T + b).argmax(1) == y[te]).float().mean().item()
    a0 = acc(W0, lin.bias.detach()); opt = torch.optim.AdamW(lin.parameters(), lr=lr, eps=1e-8, weight_decay=1e-8); w = math.ceil(.06 * T)
    bound = lr * sum(sched(t, T, w) for t in range(T))
    for t in range(T):
        opt.param_groups[0]["lr"] = lr * sched(t, T, w); i = torch.randint(0, n, (32,))
        torch.nn.functional.cross_entropy(lin(X[tr][i]), y[tr][i]).backward(); opt.step(); opt.zero_grad()
    W = lin.weight.detach(); M = W - W0; Wc, bc, _ = ridge_loo(X[tr], y[tr], 2)
    bayes = 0.5 * (1 + math.erf(D2 ** .5 / 2 / 2 ** .5))
    print(f"{D:5d} {T:5d} {lr:6.0e} | {bound:7.4f} {M.abs().max():8.4f} {M.square().mean().sqrt():8.4f} {W0.square().mean().sqrt():9.4f} "
          f"{torch.cosine_similarity(W.flatten(), W0.flatten(), dim=0):7.4f} | {a0:.3f}, {acc(W, lin.bias.detach()):.3f}, {acc(Wc, bc):.3f}, {bayes:.3f}")
