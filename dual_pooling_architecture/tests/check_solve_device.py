"""Solving the v3 head on the CPU and on the GPU gives the same head (server/lab.py solves large ones on the CPU). Needs a GPU.
The option device="cpu", which needs less main memory, gives the same bits as features that lie in main memory already.

    python dual_pooling_architecture/tests/check_solve_device.py [encoder folder]"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import dual_pooling_em as E                                                         # noqa: E402

CLS, SEP, PAD, dev = 2, 3, 0, "cuda"
torch.manual_seed(0)
encoder = E._load_encoder(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../../eval/models/helabert_small_new")).to(dev).eval()
solve, where = E.ridge_loo, "cuda"


def move(v, d):
    return v.to(d) if torch.is_tensor(v) else tuple(move(x, d) for x in v) if isinstance(v, tuple) else v


def there(X, y, C, **k):
    out = solve(X.to(where), y.to(where), C, **k)
    used.append(out[0].device.type)
    return move(out, X.device)


used, E.ridge_loo = [], there
# (name, rows, pair, classes): more rows than features, fewer rows than features, regression
for name, n, pair, C in (("one text", 6000, False, 5), ("pairs", 2500, True, 3), ("pairs, regression", 1200, True, 1)):
    rows, y = [], []
    for i in range(n):
        a, b = (torch.randint(100, 30000, (int(torch.randint(5, 25, (1,))),)).tolist() for _ in "ab")
        c = i % max(C, 2)
        a[0] = 50 + c if torch.rand(1) < .7 else a[0]                               # a noisy hint in the first token
        if pair and c and torch.rand(1) < .7:
            b[:4] = a[:4]                                                           # and a noisy overlap of the two texts
        rows.append([CLS, *a, SEP] + ([*b, SEP] if pair else []))
        y.append(c if C > 1 else c + float(torch.randn(1)) * .3)
    heads, seconds = [], []
    for where in ("cuda", "cpu"):
        m = E.EMDualPoolingClassifier(encoder, C, pair, [PAD, CLS, SEP], CLS, SEP, **E.EM_VARIANTS["V3"]).to(dev)
        t = time.time()
        info = m.fit_start(rows, y, PAD)
        seconds.append(time.time() - t)
        heads.append((m, info))
    assert used == ["cuda"] * (len(used) // 2) + ["cpu"] * (len(used) // 2) and used
    used.clear()
    (g, gi), (c, ci) = heads
    worst = max(((p - q).abs().max() / p.square().mean().sqrt().clamp(min=1e-12)).item() for p, q in zip(g.head.state_dict().values(), c.head.state_dict().values()))
    k = max(map(len, rows[:64]))
    ids = torch.tensor([r + [PAD] * (k - len(r)) for r in rows[:64]], device=dev)
    with torch.no_grad():
        z = [m.eval()(ids, (torch.arange(k)[None] < torch.tensor([len(r) for r in rows[:64]])[:, None]).long().to(dev)).logits for m in (g, c)]
    diff = ((z[0] - z[1]).abs().max() / z[0].std()).item()
    print(f"{name}: {n} rows, {g.head.out.in_features} features, penalty {gi['lam']:.0f} and {ci['lam']:.0f}, leave-one-out loss {gi['loo_loss']:.8f} and {ci['loo_loss']:.8f}, "
          f"largest difference: parameters {worst:.1e} of their rms, logits {diff:.1e} of their sd; {seconds[0]:.0f} s and {seconds[1]:.0f} s", flush=True)
    assert gi["lam"] == ci["lam"] and gi["round"] == ci["round"] and diff < 1e-3
sys.path.insert(0, os.path.join(HERE, "../server"))
from lab import solve_with_room                                                     # noqa: E402

twice = solve_with_room(solve_with_room(solve, 0), 0)                               # as in lab.py, which its own modules import again
for n, D, C in ((700, 9000, 3), (800, 4097, 2), (600, 8192, 1), (2500, 1200, 5)):    # more features than rows (one block, several), regression, fewer features
    X, y = torch.randn(n, D, device=dev) * torch.rand(D, device=dev) + 1, torch.randint(0, C, (n,), device=dev)
    y = y if C > 1 else X[:, 0] + torch.randn(n, device=dev)
    X0 = X.clone()
    for options in ({}, {"one_se": True}, {"downdate": True}):
        a = move(solve(X.cpu(), y.cpu(), C, **options), X.device)
        for b in (solve(X, y, C, device="cpu", **options), twice(X, y, C, **options)):
            flat = lambda o: [t for v in o for t in (v if isinstance(v, tuple) else (v,))]                       # noqa: E731
            assert all(torch.equal(p, q) and p.device == q.device if torch.is_tensor(p) else p == q for p, q in zip(flat(a), flat(b), strict=True))
    assert torch.equal(X, X0)
print("device='cpu': same bits as from main memory, also when wrapped twice; the features stay as they are")
print("ok")
