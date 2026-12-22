"""The EM head on CPU: (1) logits against a plain loop, masks, padding; (2) its closed-form start on synthetic sparse evidence."""
import os
import sys, types, warnings, math
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import numpy as np, torch, lab_heads
from lab_heads import EM, build_head, soft_match
torch.manual_seed(0); torch.set_num_threads(8)
cfg = types.SimpleNamespace(hidden_dropout_prob=0.1); H, B, n = 24, 4, 18
h0, h = torch.randn(B, n, H), torch.randn(B, n, H); ma = torch.zeros(B, n, dtype=torch.bool); mb = ma.clone()
for i, (a, b) in enumerate(((3, 9), (5, 4), (1, 12), (7, 2))): ma[i, 1:1 + a] = True; mb[i, 2 + a:2 + a + b] = True
head = EM(H, 3, True, cfg).eval(); [p.data.normal_() for p in head.query.values()]; head.mu.normal_(); head.sd.uniform_(.5, 2)
z = head([h0, h], ma, mb); err = 0
for i in range(B):
    blocks, S = [h[i, 0]], []
    segs = (h[i][ma[i]], h[i][mb[i]]); S += list(segs)
    for x in (h0[i], h[i]):
        for p, q in ((x[ma[i]], x[mb[i]]), (x[mb[i]], x[ma[i]])):
            g = torch.stack([torch.softmax(torch.cosine_similarity(t[None], q, dim=-1) / .05, 0) @ q for t in p]); S.append(torch.cat([(p - g).abs(), p * g], -1))
    f = torch.cat(blocks + [X.mean(0) for X in S] + [torch.cat([torch.softmax((X - X.mean(0)) @ head.query[str(j)][k], 0) @ X for k in range(3)]) for j, X in enumerate(S)])
    err = max(err, (head.out((f - head.mu) / head.sd) - z[i]).abs().max().item())
pad = lambda m: torch.cat([m, torch.zeros(B, 5, dtype=torch.bool)], 1); wide = lambda x: torch.cat([x, 99 * torch.randn(B, 5, H)], 1)
print(f"logits vs loop {err:.1e}; padding changes {(head([wide(h0), wide(h)], pad(ma), pad(mb)) - z).abs().max():.1e}")
# (2) one informative token among 30 (shift delta), 3 classes with their own directions; [CLS] carries nothing
H, N, L, C, dl = 48, 4000, 30, 3, 4.0
dirs = torch.linalg.qr(torch.randn(H, C))[0].T * dl; y = np.random.default_rng(0).integers(0, C, N)
X = torch.randn(N, L + 2, H); pos = torch.randint(1, L + 1, (N,)); X[torch.arange(N), pos] += dirs[torch.tensor(y)]
class Net(torch.nn.Module):
    def __init__(s, head): super().__init__(); s.head = head
    def encoder(s, input_ids, attention_mask, output_hidden_states): return types.SimpleNamespace(last_hidden_state=X[input_ids[:, 1]])
def batcher(ids):
    i = torch.tensor(np.stack(ids)); m = torch.zeros(len(ids), L + 2, dtype=torch.bool); m[:, 1:L + 1] = True; return i, m.long(), m, torch.zeros_like(m)
ids = [np.array([0, k] + [0] * L) for k in range(N)]; tr = N * 3 // 4
bayes = torch.logsumexp(X[:, 1:L + 1] @ dirs.T, 1).argmax(1).numpy()
print("Bayes accuracy", round((bayes[tr:] == y[tr:]).mean(), 3))
lab_heads.HEADS.update(R2=(EM, dict(rel=(), rounds=2)), R3=(EM, dict(rel=(), rounds=3)))
for name in ("EM_none", "EM_rand", "EM_norel", "EM_loo", "R2", "EM2s"):
    net = Net(build_head(name, H, C, False, cfg)); net.head.warm_start(net, ids[:tr], y[:tr], batcher, None, 4096)
    net.eval(); m = torch.zeros(N - tr, L + 2, dtype=torch.bool); m[:, 1:L + 1] = True
    acc = (net.head(X[tr:], m, torch.zeros_like(m)).argmax(1).numpy() == y[tr:]).mean()
    q = net.head.query["0"] if net.head.query else None
    cos = "" if q is None else " cos(q_k, true direction) " + " ".join(f"{torch.cosine_similarity(q[k], dirs[k] - dirs.mean(0), dim=0):.2f}" for k in range(C))
    print(f"{name:9s} test accuracy {acc:.3f}  {({k: round(v, 3) for k, v in net.head.report().items()})}{cos}")
