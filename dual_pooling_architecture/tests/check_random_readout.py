"""How much class separation does a random linear readout see? E over random r of (r.d)^2 / (r'S r) against d'S^-1 d.
Claim: 1/D for S = s^2 I, and |d|^2 / tr S in general (r'S r concentrates at its mean)."""
import torch; torch.manual_seed(0)
for D, decay in ((384, 0.0), (1920, 0.0), (384, 3.0), (1920, 3.0)):
    e = torch.exp(-decay * torch.arange(D) / D * 2.3); d = torch.randn(D) * e.sqrt(); r = torch.randn(4000, D)
    seen = ((r @ d) ** 2 / (r ** 2 @ e)).mean(); best = (d ** 2 / e).sum()
    print(f"D={D:4d} spectrum over {decay:.0f} decades: seen/best {seen / best:.5f}  1/D {1 / D:.5f}  |d|^2/(tr S * best) {(d @ d) / e.sum() / best:.5f}")
