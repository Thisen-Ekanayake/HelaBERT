"""How fast a linear readout moves under Adam, in the units of its output (dual_pooling_v3.md, Proposition 1b), and what that does to a
fitted readout. Frozen correlated features, D inputs, regression on a target of standard deviation 1, the readout starts at the ridge
solution. One Adam step changes a new row's output by about eta * D * E|x| if the gradient's signs agree with the row, and by about
eta * sqrt(D) if they do not; the loss then rises until the learning rate has decayed."""
import torch; torch.set_num_threads(8)
torch.manual_seed(0); n, m, eta, T = 1500, 2000, 2e-5, 400
for D in (400, 4000, 24000):
    A = torch.randn(30, D) / 30 ** .5; F = torch.randn(n + m, 30); X = F @ A * .7 + torch.randn(n + m, D) * .7                # 30 common factors plus noise
    y = F[:, :5].sum(1) / 5 ** .5 + .5 * torch.randn(n + m); y = (y - y.mean()) / y.std(); Z, Zt, t, tt = X[:n], X[n:], y[:n], y[n:]
    K = Z @ Z.T; best = min(((lam, (Zt @ (Z.T @ torch.linalg.solve(K + lam * D * torch.eye(n), t)) - tt).square().mean().item()) for lam in (.01, .1, 1, 10)), key=lambda v: v[1])
    w0 = Z.T @ torch.linalg.solve(K + best[0] * D * torch.eye(n), t); out = []
    for mult in (1.0, 400 / D):
        w = w0.clone().requires_grad_(); opt = torch.optim.Adam([w], lr=eta * mult); g = torch.Generator().manual_seed(1); step1 = None; worst = 0
        for s in range(T):
            i = torch.randperm(n, generator=g)[:32]; r = Z[i] @ w - t[i] + .3 * torch.randn(32, generator=g)                     # noise of the size of the residuals: the encoder's own changes
            opt.zero_grad(); r.square().mean().backward(); opt.param_groups[0]["lr"] = eta * mult * (1 - s / T); opt.step()
            if s == 0: step1 = (Zt @ (w.detach() - w0)).std().item()
            if s % 20 == 19: worst = max(worst, (Zt @ w.detach() - tt).square().mean().item())
        out.append(f"rate x{mult:.3g}: first step moves the output by {step1:.4f}, worst loss {worst:.3f}, cosine with the start {torch.cosine_similarity(w.detach(), w0, dim=0):.3f}")
    print(f"D {D:6d}: rms of the fitted weights {w0.square().mean().sqrt():.5f}, eta D E|x| = {eta * D * X.abs().mean():.3f}, loss of the fit {best[1]:.3f}\n   " + "\n   ".join(out))
