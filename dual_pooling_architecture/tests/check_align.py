"""Unit checks of the Align head on CPU: masks, padding invariance, segment symmetry, single text, zero-start residual, gradients."""
import os
import sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch
from lab_heads import HEADS, Align, build_head, soft_match, mean_pool
torch.manual_seed(0)
cfg = types.SimpleNamespace(hidden_dropout_prob=0.1); H, B, n = 48, 4, 20
h = torch.randn(B, n, H); ma = torch.zeros(B, n, dtype=torch.bool); mb = ma.clone()
la, lb = [3, 5, 1, 7], [9, 4, 12, 2]
for i in range(B): ma[i, 1:1 + la[i]] = True; mb[i, 2 + la[i]:2 + la[i] + lb[i]] = True
# soft match against a loop
g, c = soft_match(h, mb, 0.05); e = 0
for i in range(B):
    for j in range(n):
        o = h[i][mb[i]]; s = torch.cosine_similarity(h[i, j][None], o, dim=-1); e = max(e, (torch.softmax(s / .05, 0) @ o - g[i, j]).abs().max().item(), abs(s.max() - c[i, j]).item())
print(f"soft match vs loop: max error {e:.1e}")
for name in ("T_mlp", "T2_mlp", "T_lin", "T_wr", "S_dual_rel_mlp", "TB_warm", "TS", "TBS2"):
    head = build_head(name, H, 3, True, cfg).eval(); core = head; head = core if not core.needs_layers else type('W', (torch.nn.Module,), {'forward': lambda s, x, a, b: s.m([x * .5, x], a, b)})(); setattr(head, 'm', core) if head is not core else None; z = head(h, ma, mb)
    h2 = torch.cat([h, torch.randn(B, 6, H) * 50], 1); pad = lambda m: torch.cat([m, torch.zeros(B, 6, dtype=torch.bool)], 1)
    e_pad = (head(h2, pad(ma), pad(mb)) - z).abs().max().item()
    h3 = h.clone(); out = ~(ma | mb); out[:, 0] = False; h3[out] += 100.0
    e_sep = (head(h3, ma, mb) - z).abs().max().item()
    e_one = max((head(h[i:i + 1], ma[i:i + 1], mb[i:i + 1]) - z[i]).abs().max().item() for i in range(B))
    head.train(); x = h.clone().requires_grad_(True); head(x, ma, mb).square().sum().backward()
    dead = [k for k, p in head.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"{name:15s} pads change logits by {e_pad:.1e}, [SEP] by {e_sep:.1e}, batch of 1 by {e_one:.1e}; no gradient at start: {dead}")
for name in ("T_mlp", "T_wr"):
    s1 = build_head(name, H, 2, False, cfg).eval(); z = s1(h, ma, torch.zeros_like(mb)); print(f"{name} single text: {tuple(z.shape)}, finite {bool(torch.isfinite(z).all())}, params {sum(p.numel() for p in s1.parameters())}")
# half precision: large hidden values must not overflow
with torch.autocast("cpu", dtype=torch.bfloat16): print("bf16 finite:", bool(torch.isfinite(build_head("T_mlp", H, 2, True, cfg)(h * 40, ma, mb)).all()))
